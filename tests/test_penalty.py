"""The writable queue and the penalty rule (Adversary mode), in both simulators."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from eval.harness import zen_rules
from scripts.make_penalty_vectors import pick_sequence
from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.penalty import PenaltyRule
from sim.reference.pieces import PieceType
from sim.reference.rng import piece_at
from sim.vectorized import agreement, env as V
from sim.vectorized.penalty import PenaltyConfig, PenaltyRules

VECTORS = Path(__file__).resolve().parent.parent / "testdata" / "vectors" / "penalty.json"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_shared_vectors_reference_and_batched():
    cases = json.loads(VECTORS.read_text(encoding="utf-8"))
    assert {(c["settings"]["window"], c["settings"]["trigger"]) for c in cases} >= {
        (w, t) for w in (70, None) for t in ("worsening", "any")}
    for c in cases:
        ref = PenaltyRule(**c["settings"])
        vec = PenaltyRules(1, PenaltyConfig(**c["settings"]))
        for i, s in enumerate(c["picks"]):
            assert int(ref.chooser() == "player") == int(vec.left[0] > 0) == c["player"][i]
            would = bool(vec.would_trigger()[0, s])
            started = bool(vec.record(torch.tensor([s]))[0])
            assert int(ref.record(s)) == int(started) == int(would) == c["started"][i]
            assert ref.penalty_left == int(vec.left[0]) == c["left"][i]
            assert ref.skew() == float(vec.skew()[0])
            assert abs(ref.skew() - c["skew"][i]) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trigger", ["worsening", "any"])
@pytest.mark.parametrize("window", [70, 20, None])
def test_batched_rule_matches_reference(window, trigger, device):
    """2,000 random sequences per window and trigger: 12,000 in all (per device)."""
    r = random.Random(f"{window}{trigger}")
    n, length = 2000, 160
    cfg = dict(threshold_sd=r.choice((2.5, 3.0)), penalty_picks=r.choice((1, 3, 5)), window=window, trigger=trigger)
    seqs = [pick_sequence(r, length) for _ in range(n)]
    refs = [PenaltyRule(**cfg) for _ in range(n)]
    vec = PenaltyRules(n, PenaltyConfig(**cfg), device)
    picks = torch.tensor(seqs, device=device)
    penalties = 0
    for i in range(length):
        would = vec.would_trigger().gather(1, picks[:, i:i + 1]).squeeze(1)
        started = vec.record(picks[:, i])
        assert torch.equal(started, would)
        want = [ref.record(q[i]) for ref, q in zip(refs, seqs)]
        assert started.tolist() == want, i
        assert vec.left.tolist() == [ref.penalty_left for ref in refs], i
        penalties += sum(want)
        if i % 10 == 9:
            assert vec.skew().tolist() == [ref.skew() for ref in refs], i
    assert penalties > n


def test_penalty_pieces_are_not_counted_and_do_not_stack():
    for rule in (PenaltyRule(penalty_picks=5), None):
        vec = PenaltyRules(1, PenaltyConfig(penalty_picks=5))
        rec = (lambda s: rule.record(s)) if rule else (lambda s: bool(vec.record(torch.tensor([s]))[0]))
        left = (lambda: rule.penalty_left) if rule else (lambda: int(vec.left[0]))
        count = (lambda: len(rule.picks)) if rule else (lambda: int(vec.n[0]))
        for _ in range(13):
            assert not rec(0)  # far over the limit, but below min_picks
        assert rec(0) and left() == 5 and count() == 14
        for k in range(5):  # more of the same shape during the penalty: not counted, no new penalty
            assert not rec(0) and left() == 4 - k and count() == 14
        assert rec(0) and count() == 15  # the Adversary's own next pick is checked again


def test_reset_game_starts_with_an_empty_history():
    vec = PenaltyRules(2, PenaltyConfig())
    for _ in range(14):
        vec.record(torch.tensor([0, 0]))
    assert vec.left.tolist() == [3, 3]
    vec.reset(torch.tensor([True, False]))
    assert vec.left.tolist() == [0, 3] and vec.n.tolist() == [0, 14] and float(vec.skew()[0]) == 0.0
    # The old history must not leak back in through the window: replay against a fresh reference.
    ref, r = PenaltyRule(), random.Random(1)
    for s in pick_sequence(r, 200):
        assert bool(vec.record(torch.tensor([s, s]))[0]) == ref.record(s)
        assert float(vec.skew()[0]) == ref.skew()


@pytest.mark.parametrize("trigger", ["worsening", "any"])
@pytest.mark.parametrize("window", [70, None])
def test_seven_bag_never_triggers(window, trigger):
    """Even at 2 sd and wherever the bag boundary falls relative to the first counted pick."""
    n = 210
    seeds = torch.arange(n) * 7919 - 99
    vec = PenaltyRules(n, PenaltyConfig(threshold_sd=2.0, window=window, trigger=trigger))
    zero = torch.zeros(n, dtype=torch.int64)
    opening = torch.zeros(n, V.MAX_OPENING, dtype=torch.int64)
    for i in range(1000):
        shape = V.rng.piece_at(seeds, opening, zero, torch.arange(n) % 7 + i) - 1
        assert not vec.record(shape).any()


def test_first_hold_uses_next_and_the_filler():
    rules = zen_rules([5])[0]
    s = E.start_dealt(E.new_game(rules))
    bag = [piece_at(5, (), i) for i in range(12)]
    assert s.active.type == bag[0] and s.preview() == [bag[1]]
    b = V.start_dealt(V.reset([rules]))
    # Turn 1 without hold, then deal an I: Next is I, and the filler comes from the bag.
    first = next(p for p in PL.hard_drop_placements(s) if not p.hold)
    s = PL.afterstate(s, first).state
    b = V.step(b, torch.tensor([int(V.slots(b).valid[0].nonzero()[0])]))
    s = E.deal(s, PieceType.I)
    b = V.deal(b, torch.tensor([1]), torch.tensor([True]))
    assert s.queue[s.next_index:] == (PieceType.I, bag[3]) and s.preview() == [PieceType.I]
    # First hold: the held piece is the active one, Next (I) is placed, and the filler comes in.
    held = next(p for p in PL.hard_drop_placements(s) if p.hold)
    assert held.piece.type is PieceType.I
    active = s.active.type
    s = PL.afterstate(s, held).state
    sl = V.slots(b)
    b = V.step(b, torch.tensor([int((sl.valid[0] & (sl.hold[0] == 1)).nonzero()[0])]), sl)
    assert s.hold == active and s.active.type == bag[3]
    assert (int(b.hold[0]), int(b.piece[0]), int(b.next_index[0])) == (active, bag[3], s.next_index)
    # With a piece in hold, a deal fills one entry only.
    s = E.deal(s, PieceType.O)
    assert s.queue[s.next_index:] == (PieceType.O,)
    b = V.deal(b, torch.tensor([2]), torch.tensor([True]))
    assert int(V.queue_at(b, b.next_index)[0]) == PieceType.O


def test_unfilled_queue_is_an_error():
    s = E.start_dealt(E.new_game(zen_rules([5])[0]))
    held = next(p for p in PL.hard_drop_placements(s) if p.hold)
    s = PL.afterstate(s, held).state
    with pytest.raises(IndexError):  # nobody has dealt Next
        PL.afterstate(s, PL.hard_drop_placements(s)[0])


@pytest.mark.parametrize("device", DEVICES)
def test_dealt_games_agree(device):
    stats = agreement.run(games=60, pieces=90, device=device, seed=5, chunk=60, dealt=True)
    assert stats["penalties"] > 20 and stats["first_holds"] > 10 and stats["steps"] > 2000


def test_reset_rows_restarts_a_dealt_game():
    seeds = [11, -5, 1 << 40, 7]
    b = V.start_dealt(V.reset(zen_rules(seeds)), torch.tensor([True, True, False, False]))
    for _ in range(5):
        b = V.deal(b, torch.tensor([4, 4, 4, 4]), b.dealt & (b.pieces > 0))
        s = V.slots(b)
        b = V.step(b, s.valid.to(torch.int8).argmax(1), s)
    mask = torch.tensor([True, False, True, False])
    got = V.reset_rows(b, mask, torch.tensor([99, 1, 1234, 1]))
    fresh = V.reset(zen_rules([99, 1, 1234, 1]))
    fresh = V.start_dealt(fresh, b.dealt)
    for name, t in got.__dict__.items():
        want = getattr(fresh, name)
        if name == "opening":  # only the filled entries matter
            t, want = t[:, :3] * b.dealt.unsqueeze(1), want[:, :3] * b.dealt.unsqueeze(1)
        assert torch.equal(t[mask], want[mask]), name
