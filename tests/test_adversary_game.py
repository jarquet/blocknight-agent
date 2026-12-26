"""The Player-against-dealer loop (train/adversary/game.py, match.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from eval.harness import play as harness_play, value_policy, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import OFF, PenaltyConfig, PenaltyRules
from train.adversary import game as G, match as M
from train.adversary.model import CONTEXT, AdversaryNet, encode, load_player

V1 = Path(__file__).resolve().parent.parent / "train" / "value_rl" / "checkpoints" / "v1.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _mid_game(n: int, turns: int, hold_from: int = 0) -> V.Batch:
    """Dealt games after a few random moves; hold is not used before turn `hold_from`."""
    gen = torch.Generator().manual_seed(4)
    b = V.start_dealt(V.reset(zen_rules(list(range(n)))))
    for i in range(turns):
        if i:
            b = V.deal(b, torch.randint(1, 8, (n,), generator=gen), b.outcome == 0)
        s = V.slots(b)
        ok = s.valid & ((s.hold == 0) | (i >= hold_from))
        b = V.step(b, torch.rand(ok.shape, generator=gen).masked_fill(~ok, -1).argmax(1), s)
    return b


@pytest.mark.parametrize("turns,hold_from", [(6, 0), (12, 0), (5, 99)])
def test_penalty_values_match_seven_full_evaluations(turns, hold_from):
    net = load_player(V1)
    b = _mid_game(24, turns, hold_from)
    assert hold_from == 0 or bool((b.hold == 0).all())
    got = G.penalty_values(net, 0.99, b)
    for shape in range(7):
        c = V.deal(b, torch.full((b.n,), shape + 1), torch.ones(b.n, dtype=torch.bool))
        _, aft, q = G.placement_values(lambda bd, cx, g: net(bd, cx).detach(), 0.99, c)
        assert torch.allclose(got[:, shape], G.scatter_max(q, aft.game, b.n), atol=1e-3)


def test_bag_dealer_replays_the_normal_seeded_game():
    """The writable queue with the bag dealer plays the same games as the untouched harness."""
    seeds = list(range(50, 58))
    want = harness_play(value_policy(V1, DEVICE, bf16=False), seeds, 120, DEVICE)
    got = M.play(load_player(V1, DEVICE), G.Bag(), seeds, 120, PenaltyConfig(), DEVICE)
    assert got["pieces"] == want["pieces"] and got["lines"] == want["lines"]
    assert sum(got["penalties"]) == 0


def test_match_bookkeeping_with_a_penalized_dealer():
    r = M.play(load_player(V1, DEVICE), G.AlternateSZ(), list(range(8)), 80, PenaltyConfig(penalty_picks=3), DEVICE)
    s = M.summarize(r, 80)
    assert s["penalties"] > 0 and s["avoidable_penalties"] == s["penalties"]
    for i in range(8):
        assert r["adversary_picks"][i] + r["player_picks"][i] == r["pieces"][i] - 1  # none in the first turn
        assert r["player_picks"][i] <= 3 * r["penalties"][i]
        assert sum(r["mix_adversary"][i]) == r["adversary_picks"][i] == r["mix_adversary"][i][3] + r["mix_adversary"][i][4]


def test_avoiding_dealer_takes_no_avoidable_penalty():
    torch.manual_seed(0)
    dealer = G.Net(AdversaryNet().to(DEVICE).eval(), avoid=True)
    r = M.play(load_player(V1, DEVICE), dealer, list(range(8)), 80, PenaltyConfig(), DEVICE)
    assert sum(r["avoidable"]) == 0
    raw = M.play(load_player(V1, DEVICE), G.Net(dealer.net), list(range(8)), 80, OFF, DEVICE)
    assert sum(raw["penalties"]) == 0 and sum(raw["player_picks"]) == 0


def test_encode():
    b = _mid_game(5, 6)
    pen = PenaltyRules(5, PenaltyConfig())
    for _ in range(14):
        pen.record(torch.full((5,), 3))
    board, ctx = encode(b, pen)
    assert board.shape == (5, 1, 24, 10) and ctx.shape == (5, CONTEXT)
    assert torch.equal(ctx[:, :7].argmax(1) + 1, b.piece) and torch.equal(ctx[:, 7:15].argmax(1), b.hold)
    assert ctx[:, 16:23].argmax(1).tolist() == [3] * 5 and ctx[0, 24] == 3 / 5


def test_seed_sets_are_disjoint():
    from eval.harness import eval_seeds  # noqa: PLC0415

    sets = [set(eval_seeds(1000)), set(M.seeds_for("eval", 1000)), set(M.seeds_for("val", 1000))]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]


def _win_net():
    from train.adversary.train_player_win import DEFAULTS, start_net
    return start_net(DEFAULTS | {"init": str(V1)}, DEVICE)[0].eval()


def test_win_player_starts_with_the_lines_players_ranking():
    """Widening and rescaling keep the order of placements that clear no line; decided games are extreme."""
    from train.adversary import win as W
    b = _mid_game(24, 8).to(DEVICE) if hasattr(V.Batch, "to") else _mid_game(24, 8).map(lambda t: t.to(DEVICE))
    pen = PenaltyRules(b.n, PenaltyConfig(), DEVICE)
    lines = load_player(V1, DEVICE)
    _, aft, logit, _, _ = W.placements(_win_net(), b, pen, 500)
    _, _, q = G.placement_values(lambda bd, cx, g: G.values(lines, bd, cx), 1.0, b)
    same = ~G.topped_out(aft.after) & (aft.after.lines == b.lines[aft.game])
    assert same.sum() > 100
    assert torch.allclose(logit[same], (q[same] - 15) / 4, atol=1e-3)
    _, aft, logit, _, _ = W.placements(_win_net(), b, pen, int(b.pieces.max()) + 1)
    at_cap = ~G.topped_out(aft.after) & (aft.after.pieces >= int(b.pieces.max()) + 1)
    assert bool(at_cap.any()) and bool((logit[at_cap] == W.SURE).all())


def test_win_player_penalty_values_match_dealing_each_shape():
    """The pick it makes in a penalty sees the state it will place in: Next filled, one penalty piece fewer."""
    from train.adversary import win as W
    b = _mid_game(12, 7).map(lambda t: t.to(DEVICE))
    pen = PenaltyRules(b.n, PenaltyConfig(), DEVICE)
    pen.left += 2
    net = _win_net()
    with torch.no_grad():
        net.head[0].weight[:, -10:] = torch.randn_like(net.head[0].weight[:, -10:]) / 10
    got = W.penalty_values(net, b, pen, 200)
    for shape in range(7):
        c = V.deal(b, torch.full((b.n,), shape + 1, device=DEVICE), torch.ones(b.n, dtype=torch.bool, device=DEVICE))
        after = pen.take(torch.arange(b.n, device=DEVICE))
        after.record(torch.full((b.n,), shape, device=DEVICE))
        _, aft, logit, _, _ = W.placements(net, c, after, 200)
        want = torch.full((b.n,), -2 * W.SURE, device=DEVICE).scatter_reduce(0, aft.game, logit, "amax")
        assert torch.allclose(got[:, shape], want, atol=1e-3)


def test_win_player_plays_a_match():
    r = M.play(_win_net(), G.AlternateSZ(), list(range(8)), 60, PenaltyConfig(), DEVICE)
    assert all(p <= 60 for p in r["pieces"]) and sum(r["player_picks"]) > 0
