"""Export Player vs Adversary for the phone (ADR 0013): the two networks, the chance inputs, and vectors.

    python -m export.export_match

Writes, for the agent app (export/, shipped as assets):
  match_player.onnx/.json      the Player without Hold that plays to reach the piece cap (context 26, output = logit of winning)
  match_adversary.onnx/.json   the Adversary (7 values, one per shape; the odds are softmax(value / dial)), "role": "adversary"
  match_chance.bin             log10 of P(feature >= v) for a random dealer: the Adversary's chance inputs
and testdata/vectors/match_turns.json (whole turns of simulated matches). train/adversary is the source of truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from eval.harness import zen_rules
from sim.vectorized import env as V
from sim.vectorized.chance import FEATURES, cached
from sim.vectorized.tables import on  # noqa: F401  (loads the piece tables)
from train.adversary import game as G, win as W
from train.adversary.dial import COUNT, odds
from train.adversary.model import encode, load_adversary, load_player

WINDOW = 280
VECTORS = Path("testdata/vectors")


def write_chance(path: Path) -> None:
    """Little-endian: window, then for n = 0..window and each feature: first, count, count floats. Below `first` the
    log is 0, and from first + count on it is the last float."""
    tail = cached(WINDOW, "cpu").tail.numpy().astype("<f4")
    with path.open("wb") as f:
        f.write(struct.pack("<i", WINDOW))
        for n in range(WINDOW + 1):
            for k in range(len(FEATURES)):
                row = tail[n, k]
                nonzero = np.flatnonzero(row != 0)
                first = int(nonzero[0]) if len(nonzero) else 0
                last = int(np.flatnonzero(row != row[-1])[-1]) + 1 if len(nonzero) and (row != row[-1]).any() else first
                part = row[first:last + 1]
                f.write(struct.pack("<ii", first, len(part)) + part.tobytes())


def export_net(net, context: int, out: Path, output: str) -> str:
    net = net.eval()
    n = torch.export.Dim("n", min=1, max=4096)
    prog = torch.onnx.export(net, (torch.zeros(80, 1, 24, 10), torch.zeros(80, context)), dynamo=True, opset_version=18,
                             external_data=False, verbose=False, input_names=["board", "ctx"], output_names=[output],
                             dynamic_shapes={"board": {0: n}, "ctx": {0: n}})
    prog.optimize()
    prog.save(str(out), external_data=False)
    return hashlib.sha256(out.read_bytes()).hexdigest()


@torch.no_grad()
def write_turns(path: Path, player, adversary, dial: float, cap: int, games: int = 6) -> None:
    """Whole turns: what the game knows after a lock, the odds, the piece drawn, and the placement the Player answers with."""
    names = "IOTSZJL"
    now: dict = {}
    gen = torch.Generator().manual_seed(3)

    def deal(turn: G.Turn, _) -> torch.Tensor:
        now["q"] = G.values(adversary, *encode(turn.b, turn.pen, adversary.context, turn.cap))
        now["odds"] = odds(now["q"], torch.ones(games, dtype=torch.int64), torch.full((games,), dial, dtype=torch.float64))
        return torch.multinomial(now["odds"], 1, generator=gen).squeeze(1)

    def history(pen, g: int, end: str) -> dict:
        r = pen.recent
        assert int(pen.left[g]) == 0
        return {"picks" + end: "".join(str(int(r.hist[g, (int(r.total[g]) - int(r.n[g]) + i) % WINDOW])) for i in range(int(r.n[g]))),
                "since" + end: r.since[g].tolist(), "run" + end: int(r.run[g])}

    arena = G.Arena(V.reset(zen_rules(list(range(9001, 9001 + games))), "cpu"), COUNT, [(games, G.Uniform(3))], "cpu", cap)
    turns, alive = [], torch.ones(games, dtype=torch.bool)
    for step in range(420):
        first = arena.b.pieces == 0
        before = [history(arena.pen, g, "") for g in range(games)]
        arena.deal(None, deal)
        b = arena.b
        s, aft, logit, _, _ = W.placements(player, b, arena.pen, cap)
        row = G.chosen_row(logit, s, aft, games)
        after = aft.after.take(row)
        assert not bool(b.hold.any()) and not bool(after.hold.any())
        for g in range(games):
            if not alive[g] or (step % 7 and step > 3):
                continue
            rows = ["".join("." if c == 0 else "#" for c in line) for line in b.board[g, :40].tolist()]
            while rows and rows[-1] == "." * 10:
                rows.pop()
            mine = logit[(aft.game == g) & ~s.hold[aft.game, aft.slot].bool()]
            top = mine.sort(descending=True).values
            turns.append({
                "rows": rows, "pieces": int(b.pieces[g]), "cap": cap, "dial": dial, "first": bool(first[g]),
                "active": names[int(b.piece[g]) - 1], **before[g], **history(arena.pen, g, "_after"),
                "q": None if first[g] else [round(x, 6) for x in now["q"][g].tolist()],
                "odds": None if first[g] else [round(x, 6) for x in now["odds"][g].tolist()],
                "next": names[int(V.queue_at(b, b.next_index)[g]) - 1],
                "logit": round(float(logit[row[g]]), 5), "margin": round(float(top[0] - top[1]), 5) if len(top) > 1 else 99.0,
                "candidates": len(mine),
                "after": ["".join("." if c == 0 else "#" for c in line) for line in after.board[g, :22].tolist()]})
        alive &= ~G.topped_out(after)
        arena.advance(after)
        if bool((~alive).any()):  # finished games go on from a fresh board but are no longer written
            arena.restart(~alive, torch.arange(games) + 777)
    path.write_text(json.dumps({
        "description": "Turns of simulated matches (train/adversary/dial.py), without Hold. The state after a lock: rows bottom-up, the piece about to "
                       "spawn and the drawn pieces so far; q: the Adversary's values, and the odds at this dial; next: what was drawn; then the "
                       "Player's chosen placement: its logit, its lead on the second best, and the board after.",
        "tolerance": 1e-3, "turns": turns}) + "\n", newline="\n")
    print(len(turns), "turns, up to piece", max(t["pieces"] for t in turns))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="train/adversary/checkpoints/player_nohold1.pt")
    ap.add_argument("--adversary", default="train/adversary/checkpoints/adversary_dial_nohold.pt")
    ap.add_argument("--dial", type=float, default=0.03)
    ap.add_argument("--cap", type=int, default=4800)
    args = ap.parse_args()
    G.EXACT = True
    player, adversary = load_player(args.player), load_adversary(args.adversary)
    write_chance(Path("export/match_chance.bin"))
    assert player.nohold
    for role, net, context, path, out in (("player", player, W.CONTEXT, args.player, "value"),
                                          ("adversary", adversary, adversary.context, args.adversary, "values")):
        onnx = Path(f"export/match_{role}.onnx")
        sha = export_net(net, context, onnx, out)
        onnx.with_suffix(".json").write_text(json.dumps({
            "name": onnx.stem, "role": role, "mode": "adversary", "context": context, "reward": "win", "gamma": 1.0,
            "checkpoint": Path(path).as_posix(), "sha256": sha}, indent=1) + "\n", newline="\n")
        print(onnx, onnx.stat().st_size, "context", context)
    write_turns(VECTORS / "match_turns.json", player, adversary, args.dial, args.cap)


if __name__ == "__main__":
    main()
