"""Marquee reward vectors: for positions from Zen games, the marquee reward of every hard-drop placement.

The phone's Marquee.kt must score placements exactly as train/marquee/train.py `rewards` did in training.
Games run on the batched sim, each move the best by reward alone (so stacks rise and Zen clears happen,
which is when the "missing" term applies). Cells of each placement identify it on the Kotlin side.

    python scripts/make_marquee_vectors.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from eval.harness import zen_rules
from export.export_onnx import marquee_spec
from sim.reference import engine as E
from sim.reference.rng import piece_at
from sim.vectorized import env as V
from train.marquee.train import DEFAULTS, Target, rewards

PIECES = "_IOTSZJL"


def main() -> None:
    cfg = dict(DEFAULTS)
    tgt = Target(cfg["spacing"], "cpu")
    cases = []
    for seed in (31, 32):
        b = V.reset(zen_rules([seed]))
        phase = torch.zeros(1, dtype=torch.int64)
        for _ in range(90):
            s, aft = V.valid_afterstates(b)
            r = rewards(cfg, tgt, phase[aft.game], aft.pre, aft.after)
            cx, cy = V._cells(aft.pre.piece, aft.pre.rot, aft.pre.x, aft.pre.y)
            board = b.board[0]
            top = int(max([y for y in range(E.HEIGHT) if bool(board[y].any())], default=-1))
            queue = [PIECES[int(b.piece[0])]] + [piece_at(seed, (), int(b.next_index[0]) + i).name for i in range(3)]
            cases.append({
                "board": ["".join("." if int(board[y, x]) == 0 else "#" for x in range(E.WIDTH))
                          for y in range(top, -1, -1)],
                "active": {"piece": PIECES[int(b.piece[0])], "rot": int(b.rot[0]), "x": int(b.x[0]), "y": int(b.y[0])},
                "hold": PIECES[int(b.hold[0])] if int(b.hold[0]) else None,
                "queue": "".join(queue),
                "zen_clears": int(b.zen_clears[0]),
                "placements": [{"cells": sorted([int(x), int(y)] for x, y in zip(cx[k], cy[k])),
                                "reward": round(float(r[k]), 4)} for k in range(len(r))],
            })
            dense = torch.full(s.valid.shape, -1e9)
            dense[aft.game, aft.slot] = r + 1e-3 * torch.rand(len(r))
            b = V.step(b, dense.argmax(1), s)
        print(seed, "zen clears", int(b.zen_clears[0]))
    out = Path("testdata/vectors/marquee.json")
    out.write_text(json.dumps({
        "description": "Zen positions (board top row first, '#' filled; queue = active then 3 previews; the game's "
                       "Zen clears so far) -> the marquee reward of every hard-drop placement, by its cells.",
        **marquee_spec(cfg),
        "cases": cases}, indent=0) + "\n")
    print(out, len(cases))


if __name__ == "__main__":
    main()
