"""Parity: the Python reference sim must reproduce Block Night's Kotlin engine exactly.

The logs in testdata/oracle/ come from tools/oracle (Block Night's own core, pinned commit). Every
tick game is replayed command by command and the full-state hash compared after every tick; every
placement game compares the full PlacementFinder output (count + digest) and the state after each lock.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.pieces import PieceType
from sim.reference.rng import bag_permutation

ORACLE = Path(__file__).resolve().parent.parent / "testdata" / "oracle"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK = (1 << 64) - 1


def _lines(name: str) -> list[dict]:
    path = ORACLE / name
    if not path.exists():
        pytest.skip(f"{path} missing; run tools/oracle")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rules_from(r: dict) -> E.Rules:
    board = [0] * (E.WIDTH * E.HEIGHT)
    for index, value in r["cells"]:
        board[index] = value
    return E.Rules(
        mode=E.Mode[r["mode"]],
        speed_level=r["speed"],
        allow_hold=r["hold"],
        seed=r["seed"],
        opening=tuple(PieceType[c] for c in r["opening"]),
        initial_board=tuple(board),
        objective_lines=r["objective_lines"],
    )


def placement_digest(ps: list[PL.Placement]) -> str:
    h = FNV_OFFSET

    def mix(v: int) -> None:
        nonlocal h
        h = ((h ^ (v & MASK)) * FNV_PRIME) & MASK

    for p in ps:
        for v in (int(p.hold), int(p.piece.type), p.piece.rot, p.piece.x, p.piece.y,
                  int(p.last_was_rotation), p.last_kick):
            mix(v)
        for c in p.path:
            mix(ord(c))
        mix(-1)
    return f"{h:016x}"


def test_bags_match_oracle():
    for entry in _lines("bags.jsonl.gz"):
        for b, expected in enumerate(entry["bags"]):
            got = "".join(p.name for p in bag_permutation(entry["seed"], b))
            assert got == expected, (entry["seed"], b)


@pytest.mark.slow
def test_tick_games_match_oracle():
    games = _lines("tick_games.jsonl.gz")
    total_ticks = 0
    for g, game in enumerate(games):
        state = E.new_game(rules_from(game["rules"]))
        assert E.full_state_hash(state) == game["hashes"][0], (g, "initial")
        for t, cmds in enumerate(game["commands"]):
            state = E.step(state, [E.Command(int(c)) for c in cmds])
            assert E.full_state_hash(state) == game["hashes"][t + 1], (g, t, game["rules"]["mode"], cmds)
        total_ticks += len(game["commands"])
    assert total_ticks > 50_000


@pytest.mark.slow
def test_placement_games_match_oracle():
    games = _lines("placement_games.jsonl.gz")
    total = 0
    for g, game in enumerate(games):
        state = E.new_game(rules_from(game["rules"]))
        assert E.full_state_hash(state) == game["initial"], (g, "initial")
        for i, step in enumerate(game["steps"]):
            ps = PL.find_placements(state, kotlin_compat=True)
            assert len(ps) == step["n"], (g, i)
            assert placement_digest(ps) == step["digest"], (g, i)
            chosen = ps[step["choice"]]
            assert ("H" if chosen.hold else "") + chosen.path == step["path"]
            state = PL.afterstate(state, chosen).state
            assert E.full_state_hash(state) == step["hash"], (g, i)
        total += len(game["steps"])
    assert total > 5_000
