"""The one-threshold randomness measure (sim/vectorized/chance.py) against plain Python and exact chances."""

from __future__ import annotations

import random
from math import comb

import pytest
import torch

from sim.vectorized import chance as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def plain_features(picks: list[int], window: int) -> list[int]:
    w = picks[-window:]
    c = [w.count(s) for s in range(7)]
    run = next((i for i, s in enumerate(reversed(w)) if s != w[-1]), len(w))
    wait = max(w[::-1].index(s) if s in w else len(w) for s in range(7))
    return [sum(x * x for x in c), max(c), len(w) - min(c), c[3] + c[4], sum(a == b for a, b in zip(w, w[1:])), run, wait]


@pytest.mark.parametrize("window", [70, 20, 100])
def test_features_match_plain_python(window):
    r = random.Random(window)
    n, length = 60, 170
    seqs = []
    for g in range(n):  # from random to very lumpy
        q = [r.randrange(7)]
        while len(q) < length:
            q.append(q[-1] if r.random() < g / n else r.choice((0, 1, 2, 3, 4, 5, 6) if g % 2 else (3, 4, 4, 6)))
        seqs.append(q)
    rec, picks = C.Recent(n, DEVICE, window), torch.tensor(seqs, device=DEVICE)
    for i in range(length):
        rec = rec.after(picks[:, i])
        assert rec.features().tolist() == [plain_features(q[: i + 1], window) for q in seqs], i


@pytest.fixture(scope="module")
def tables():
    return C.build(400_000, DEVICE, batch=200_000)


def test_tails_match_exact_chances(tables):
    tail = 10 ** tables.tail[70].cpu()
    for k in (25, 30):  # S plus Z is binomial with chance 2/7
        exact = sum(comb(70, i) * (2 / 7) ** i * (5 / 7) ** (70 - i) for i in range(k, 71))
        assert abs(float(tail[3, k]) - exact) < 5 * (exact / 400_000) ** 0.5
    for k in (2, 3, 4):  # a run of at least k ends here
        assert abs(float(tail[5, k]) - 7.0 ** (1 - k)) < 5 * (7.0 ** (1 - k) / 400_000) ** 0.5


def test_a_random_dealer_falls_below_p_about_p_of_the_time(tables):
    """At any one moment. Discrete counts make it somewhat rarer, never clearly more often."""
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    rec = C.Recent(100_000, DEVICE)
    for i in range(1, 121):
        rec = rec.after(torch.randint(0, 7, (100_000,), generator=gen, device=DEVICE))
        if i in (20, 70, 120):
            p = 10 ** tables.overall(rec)
            for limit in (0.05, 0.01):
                share = float((p <= limit).float().mean())
                assert 0.4 * limit < share < 1.12 * limit, (i, limit, share)


def test_rule_trips_on_a_run_and_on_a_long_wait(tables):
    rule = C.ChanceRules(1, tables, 0.01, 3, DEVICE)
    tripped = [bool(rule.record(torch.tensor([3], device=DEVICE))[0]) for _ in range(6)]
    assert True in tripped[:5]
    rule = C.ChanceRules(1, tables, 0.01, 3, DEVICE)
    at = next(i for i in range(200) if bool(rule.record(torch.tensor([1 + i % 6], device=DEVICE))[0]))
    assert 25 < at < 60  # no I at all, otherwise perfectly even


def test_carry_reset_take_and_join(tables):
    r = random.Random(3)
    a, b = (C.ChanceRules(4, tables, 0.01, 3, DEVICE, carry=c) for c in (False, True))
    for _ in range(90):
        s = torch.tensor([r.choice((3, 4, 4, 1)) for _ in range(4)], device=DEVICE)
        would = a.would_trigger().gather(1, s.unsqueeze(1)).squeeze(1)
        assert torch.equal(a.record(s), would) and torch.equal(b.record(s), would)
    off = torch.tensor([True, False, False, True], device=DEVICE)
    kept, n = b.recent.features().tolist(), a.n.tolist()
    a.reset(off), b.reset(off)
    assert a.n.tolist() == [0, n[1], n[2], 0] and a.left[0] == 0 and b.recent.features().tolist() == kept
    order = torch.tensor([2, 0], device=DEVICE)
    j = b.join([b.take(order), b.take(torch.tensor([3, 1], device=DEVICE))])
    assert j.recent.features().tolist() == [kept[i] for i in (2, 0, 3, 1)]
    left = b.left.clone()
    assert not bool(b.record(s, torch.zeros(4, dtype=torch.bool, device=DEVICE)).any()) and torch.equal(b.left, left)


def test_mixed_players_move_like_each_alone(tables):
    """Blocks of games with a lines Player and a winning Player give the same boards as each one by itself."""
    from tests.test_adversary_game import V1, _mid_game, _win_net
    from train.adversary import game as G, win as W
    from train.adversary.model import load_player
    from train.adversary.train_adversary import best_moves
    b = _mid_game(20, 9).map(lambda t: t.to(DEVICE))
    pen = C.ChanceRules(20, tables, 0.01, 3, DEVICE, carry=True)
    cap = torch.full((20,), 150, device=DEVICE)
    lines, win = load_player(V1, DEVICE), _win_net()
    got = best_moves([lines, win], [(0, 8), (8, 20)], b, pen, cap)
    s, aft, q = G.placement_values(lambda bd, cx, g: G.values(lines, bd, cx), 0.99, b)
    assert torch.equal(got.board[:8], aft.after.take(G.chosen_row(q, s, aft, 20)).board[:8])
    s, aft, q, _, _ = W.placements(win, b, pen, cap)
    assert torch.equal(got.board[8:], aft.after.take(G.chosen_row(q, s, aft, 20)).board[8:])
    assert got.pieces.tolist() == (b.pieces + 1).tolist()


def plain_pushes(before: list[int], s: int, window: int) -> list[bool]:
    kept = before[-(window - 1):]
    c = [kept.count(x) for x in range(7)]
    since = [before[::-1].index(x) if x in before else len(before) for x in range(7)]
    repeat = bool(before) and before[-1] == s
    return [c[s] * 7 > len(kept), c[s] + 1 >= max(c), c[s] > min(c), s in (3, 4), repeat, repeat, since[s] < max(since)]


def test_pushes_match_plain_python():
    r = random.Random(8)
    seqs = [[r.choice((0, 1, 2, 3, 4, 5, 6)[g % 5:]) for _ in range(90)] for g in range(40)]
    rec, picks = C.Recent(40, DEVICE, 30), torch.tensor(seqs, device=DEVICE)
    for i in range(90):
        after = rec.after(picks[:, i])
        assert C.ChanceRules.pushes(rec, picks[:, i], after).tolist() == [plain_pushes(q[:i], q[i], 30) for q in seqs], i
        rec = after


@pytest.mark.parametrize("deal", [lambda i: 3, lambda i: 3 + i % 2, lambda i: 3 + (i // 3) % 2, lambda i: 1 + i % 6])
def test_a_lopsided_dealer_never_stops_paying(tables, deal):
    """No steady state is free: once below the limit, every pick that keeps it there is penalized."""
    rule = C.ChanceRules(1, tables, 0.01, 3, DEVICE, carry=True)
    hits = [bool(rule.record(torch.tensor([deal(i)], device=DEVICE))[0]) for i in range(1200)]
    assert sum(hits[600:900]) >= 40 and sum(hits[900:]) >= 40


def test_a_random_dealer_is_penalized_on_at_most_p_of_its_picks(tables):
    gen = torch.Generator(device=DEVICE).manual_seed(12)
    for limit in (0.05, 0.01):
        rule = C.ChanceRules(20_000, tables, limit, 3, DEVICE)
        hits = sum(int(rule.record(torch.randint(0, 7, (20_000,), generator=gen, device=DEVICE)).sum()) for _ in range(400))
        assert 0.1 * limit < hits / (20_000 * 400) < 1.05 * limit


def test_there_is_always_a_free_pick(tables):
    """Also for dealers that got themselves deep into trouble."""
    r = random.Random(21)
    rule = C.ChanceRules(64, tables, 0.05, 3, DEVICE, carry=True)
    for i in range(500):
        would = rule.would_trigger()
        assert not bool(would.all(1).any())
        lumpy = [r.choice((3, 4, 4, g % 7)) if i < 250 else r.randrange(7) for g in range(64)]
        rule.record(torch.tensor(lumpy, device=DEVICE))


def test_the_inputs_name_the_penalized_picks(tables):
    """The trainer reads them back from the inputs, to leave those picks out of its targets."""
    from tests.test_adversary_game import _mid_game
    from train.adversary.model import MATCH_CONTEXT, encode
    from train.adversary.train_adversary import WOULD
    b = _mid_game(16, 6).map(lambda t: t.to(DEVICE))
    rule = C.ChanceRules(16, tables, 0.05, 3, DEVICE)
    for i in range(2):  # two S to open the even games: a third would be penalized (1 in 49)
        rule.record(torch.tensor([3 if g % 2 == 0 else (g + i) % 7 for g in range(16)], device=DEVICE))
    _, ctx = encode(b, rule, MATCH_CONTEXT, torch.full((16,), 300, device=DEVICE))
    assert ctx.shape == (16, MATCH_CONTEXT) and bool(rule.would_trigger()[::2, 3].all())
    assert torch.equal(ctx[:, WOULD] > 0.5, rule.would_trigger())
