"""Heuristic vectors: the baseline's hand-made features for every placement in reference-sim games.

The phone's quick fallback search (android/core Heuristic.kt) scores placements with these features and the
CEM baseline weights (train/baseline_cem/weights.json). Board features come from features.board_features,
the code the baseline was trained with; landing height, eroded cells, lines and top-out follow the same
definitions as features.afterstate_features. Each game follows the baseline's own choice.

    python scripts/make_heuristic_vectors.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.make_policy_vectors import rows_top_first
from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.pieces import cells
from sim.reference.rng import piece_at
from train.baseline_cem.features import FIELD_ROWS, board_features

WEIGHTS = json.loads(Path("train/baseline_cem/weights.json").read_text())["weights"]


def features(s: E.GameState, p: PL.Placement, a: PL.Afterstate) -> list[float]:
    piece = [(p.piece.x + cx, p.piece.y + cy) for cx, cy in cells(p.piece.type, p.piece.rot)]
    landing = sum(y for _, y in piece) / 4 + 1
    rows = {y for _, y in piece}
    full = {y for y in rows
            if sum(1 for x in range(E.WIDTH) if s.board[y * E.WIDTH + x]) + sum(1 for _, py in piece if py == y)
            == E.WIDTH}
    eroded = a.lines_cleared * sum(1 for _, y in piece if y in full)
    occ = torch.tensor([[a.board[y * E.WIDTH + x] != 0 for x in range(E.WIDTH)] for y in range(FIELD_ROWS)])
    board = board_features(occ.unsqueeze(0))[0].tolist()
    return [landing, float(eroded), *board, float(a.lines_cleared), float(a.topped_out)]


def main() -> None:
    cases = []
    for seed in (21, 22):
        s = E.new_game(E.Rules(mode=E.Mode.ZEN, speed_level=1, seed=seed))
        for _ in range(60):
            queue = [s.active.type] + [piece_at(seed, (), s.next_index + i) for i in range(3)]
            options = PL.hard_drop_placements(s)
            afters = [PL.afterstate(s, p) for p in options]
            feats = [features(s, p, a) for p, a in zip(options, afters)]
            scores = [sum(f * w for f, w in zip(fs, WEIGHTS)) for fs in feats]
            best = max(range(len(scores)), key=lambda i: (scores[i], -i))
            cases.append({
                "board": rows_top_first(s.board),
                "active": {"piece": s.active.type.name, "rot": s.active.rot, "x": s.active.x, "y": s.active.y},
                "hold": s.hold.name if s.hold else None,
                "queue": "".join(t.name for t in queue),
                "placements": {p.path: [round(x, 4) for x in f] for p, f in zip(options, feats)},
                "path": options[best].path,
            })
            s = afters[best].state
            if afters[best].topped_out:
                break
    out = Path("testdata/vectors/heuristic.json")
    out.write_text(json.dumps({"description": "Observed position -> features of every hard-drop placement "
                                              "(train/baseline_cem/features.py order) and the baseline's choice. "
                                              "queue = active piece then the 3 previews; boards top row first.",
                               "weights": WEIGHTS, "cases": cases}, indent=0) + "\n")
    print(out, len(cases))


if __name__ == "__main__":
    main()
