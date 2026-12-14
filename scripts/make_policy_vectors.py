"""Policy vectors: positions from games the v1 net plays on the reference sim, with its chosen placement.

The phone-side policy (android/core Policy.kt) must pick the same placement from the same observed
position: board, active piece, hold, and the 3 previews. Rerun when the model changes:

    python scripts/make_policy_vectors.py --checkpoint train/value_rl/checkpoints/v1.pt --tag v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from export.export_onnx import load
from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.pieces import PieceType
from sim.reference.rng import piece_at

ROWS, CONTEXT = 24, 16


def encode(s: E.GameState) -> tuple[list[float], list[float]]:
    board = [1.0 if s.board[y * E.WIDTH + x] else 0.0 for y in range(ROWS) for x in range(E.WIDTH)]
    ctx = [0.0] * CONTEXT
    if s.active is not None:
        ctx[int(s.active.type) - 1] = 1.0
    ctx[7 + (int(s.hold) if s.hold is not None else 0)] = 1.0
    ctx[15] = float(s.hold_used)
    return board, ctx


def rows_top_first(board) -> list[str]:
    top = max((y for y in range(E.HEIGHT) if any(board[y * E.WIDTH:(y + 1) * E.WIDTH])), default=-1)
    return ["".join("." if board[y * E.WIDTH + x] == 0 else str(board[y * E.WIDTH + x]) for x in range(E.WIDTH))
            for y in range(top, -1, -1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--pieces", type=int, default=60)
    args = ap.parse_args()
    net, cfg = load(args.checkpoint)
    gamma = cfg["gamma"]
    cases = []
    for seed in (7, 8, 9):
        s = E.new_game(E.Rules(mode=E.Mode.ZEN, speed_level=1, seed=seed))
        for _ in range(args.pieces):
            queue = [s.active.type] + [piece_at(seed, (), s.next_index + i) for i in range(3)]
            options = PL.hard_drop_placements(s)
            afters = [PL.afterstate(s, p) for p in options]
            enc = [encode(a.state) for a in afters]
            with torch.no_grad():
                v = net(torch.tensor([b for b, _ in enc]).view(-1, 1, ROWS, E.WIDTH), torch.tensor([c for _, c in enc]))
            q = [a.lines_cleared + (0.0 if a.topped_out else gamma * float(v[i])) for i, a in enumerate(afters)]
            best = max(range(len(q)), key=lambda i: (q[i], -i))
            runner_up = max((q[i] for i in range(len(q)) if i != best), default=None)
            cases.append({
                "board": rows_top_first(s.board),
                "active": {"piece": s.active.type.name, "rot": s.active.rot, "x": s.active.x, "y": s.active.y},
                "hold": s.hold.name if s.hold else None,
                "queue": "".join(t.name for t in queue),
                "candidates": len(options),
                "path": options[best].path,
                "q": round(q[best], 5),
                "margin": round(q[best] - runner_up, 5) if runner_up is not None else None,
            })
            s = afters[best].state
            if afters[best].topped_out:
                break
    out = Path("testdata/vectors") / f"policy_{args.tag}.json"
    out.write_text(json.dumps({"description": "Observed position -> the v1 policy's placement (fp32). "
                                              "queue = active piece then the 3 previews; boards top row first.",
                               "gamma": gamma, "cases": cases}, indent=0) + "\n")
    print(out, len(cases))


if __name__ == "__main__":
    main()
