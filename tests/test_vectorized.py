"""The batched sim against the reference sim and the shared vectors."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.pieces import PieceType
from sim.reference.rng import bag_permutation
from sim.vectorized import agreement, env as V, rng as VR

VECTORS = Path(__file__).resolve().parent.parent / "testdata" / "vectors"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_bag_permutation_matches_reference(device):
    r = random.Random(3)
    seeds = [0, 1, -1, (1 << 63) - 1, -(1 << 63)] + [r.randrange(-(1 << 63), 1 << 63) for _ in range(300)]
    bags = [r.randrange(0, 10_000) for _ in seeds]
    got = VR.bag_permutation(torch.tensor(seeds, device=device), torch.tensor(bags, device=device)).cpu()
    for i, (s, b) in enumerate(zip(seeds, bags)):
        assert got[i].tolist() == [int(p) for p in bag_permutation(s, b)]


@pytest.mark.parametrize("device", DEVICES)
def test_lockstep_agreement_small(device):
    stats = agreement.run(games=60, pieces=80, device=device, seed=11, chunk=60)
    assert stats["games"] == 60 and stats["steps"] > 2000 and stats["lines"] > 0


def _rules(v: dict) -> E.Rules:
    from scripts.make_vectors import parse  # noqa: PLC0415

    r = v["rules"]
    return E.Rules(mode=E.Mode[r["mode"]], speed_level=r["speed"], allow_hold=r["hold"], seed=r["seed"],
                   opening=tuple(PieceType[c] for c in r["opening"]), initial_board=parse(r["board"]),
                   objective_lines=40 if r["mode"] == "SPRINT" else None)


def test_placement_vectors_reference_and_batched():
    from scripts.make_vectors import show  # noqa: PLC0415

    vectors = json.loads((VECTORS / "placements.json").read_text(encoding="utf-8"))
    assert {v["name"].split("-")[1] for v in vectors} == {t.name for t in PieceType}
    rules = [_rules(v) for v in vectors]
    b = V.reset(rules)
    s, after = V.afterstates(b)
    for i, v in enumerate(vectors):
        ref = E.new_game(rules[i])
        pls = PL.hard_drop_placements(ref)
        assert [p.path for p in pls] == [p["path"] for p in v["placements"]]
        slots = s.valid[i].nonzero().flatten().tolist()
        assert len(slots) == len(pls)
        for slot, p in zip(slots, v["placements"]):
            a = after.take(torch.tensor([i * V.A + slot]))
            assert show(tuple(a.board.flatten().tolist())) == p["after"]["board"], (v["name"], p["path"])
            assert int(a.score) == p["after"]["score"]
            assert int(a.outcome) == p["after"]["outcome"]


def test_rotation_vectors():
    from scripts.make_vectors import parse  # noqa: PLC0415

    vectors = json.loads((VECTORS / "rotations.json").read_text(encoding="utf-8"))
    assert len({(v["from"]["piece"], v["from"]["rot"], v["direction"]) for v in vectors}) == 56
    assert {v["kick"] for v in vectors} >= {None, 0, 1, 2, 3, 4}
    boards = torch.tensor([parse(v["board"]) for v in vectors], dtype=torch.int8).view(-1, E.HEIGHT, E.WIDTH)
    piece = torch.tensor([int(PieceType[v["from"]["piece"]]) for v in vectors])
    rot = torch.tensor([v["from"]["rot"] for v in vectors])
    x = torch.tensor([v["from"]["x"] for v in vectors])
    y = torch.tensor([v["from"]["y"] for v in vectors])
    for direction, name in ((1, "cw"), (-1, "ccw")):
        r2, x2, y2, kick, ok = V.try_rotate(boards, piece, rot, x, y, direction)
        for i, v in enumerate(vectors):
            if v["direction"] != name:
                continue
            if v["to"] is None:
                assert not ok[i]
            else:
                assert ok[i] and (int(r2[i]), int(x2[i]), int(y2[i]), int(kick[i])) == (
                    v["to"]["rot"], v["to"]["x"], v["to"]["y"], v["kick"])


def test_spin_vectors():
    from scripts.make_vectors import show  # noqa: PLC0415

    vectors = json.loads((VECTORS / "spins.json").read_text(encoding="utf-8"))
    kinds = {(v["spin"], v["lines_cleared"]) for v in vectors}
    assert {("FULL", 1), ("FULL", 2), ("FULL", 3), ("MINI", 0), ("MINI", 1)} <= kinds
    for v in vectors:
        rules = _rules(v)
        b = V.reset([rules])
        f = v["final"]
        pre = V.Batch(**{**b.__dict__, "rot": torch.tensor([f["rot"]]), "x": torch.tensor([f["x"]]),
                         "y": torch.tensor([f["y"]]), "last_rot": torch.tensor([True]),
                         "last_kick": torch.tensor([v["last_kick"]])})
        assert int(V.detect_spin(pre)) == {"MINI": 1, "FULL": 2}[v["spin"]]
        out = V.lock_and_spawn(pre)
        assert int(out.score) == v["after"]["score"] and int(out.tspins) == v["after"]["tspins"]
        assert show(tuple(out.board.flatten().tolist())) == v["after"]["board"]


def test_reset_rows_matches_reset():
    from eval.harness import zen_rules  # noqa: PLC0415

    seeds = [11, -5, 1 << 40, 7]
    b = V.reset(zen_rules(seeds))
    for _ in range(5):  # play a few pieces so the rows differ from a fresh game
        s = V.slots(b)
        b = V.step(b, s.valid.to(torch.int8).argmax(1), s)
    new = torch.tensor([99, -5, 123456789, 7])
    mask = torch.tensor([True, False, True, False])
    got = V.reset_rows(b, mask, new)
    fresh = V.reset(zen_rules([99, -5, 123456789, 7]))
    for name, t in got.__dict__.items():
        assert torch.equal(t[mask], getattr(fresh, name)[mask]), name
        assert torch.equal(t[~mask], getattr(b, name)[~mask]), name
