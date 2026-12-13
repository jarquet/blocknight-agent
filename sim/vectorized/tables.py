"""Constant tables for the batched sim, built from sim/reference so the two cannot drift apart."""

from __future__ import annotations

import torch

from sim.reference import engine as E
from sim.reference import pieces as P

NO_KICK = 99  # padding offset that never fits on the board

# CELLS[piece, rot, i] = (dx, dy); piece is the cell code 1..7, row 0 is unused.
_cells = [[[(0, 0)] * 4 for _ in range(4)]]
for t in P.PieceType:
    _cells.append([list(P.cells(t, r)) for r in range(4)])
CELLS = torch.tensor(_cells, dtype=torch.int64)  # (8, 4, 4, 2)

# KICKS[piece, from_rot, dir_index, k] = (kx, ky); dir_index 0 = CW (+1), 1 = CCW (-1).
_kicks = [[[[(NO_KICK, NO_KICK)] * 5 for _ in range(2)] for _ in range(4)] for _ in range(8)]
for t in P.PieceType:
    if t is P.PieceType.O:
        continue
    for frm in range(4):
        for d, direction in enumerate((1, -1)):
            for k, off in enumerate(P.kicks(t, frm, (frm + direction) & 3)):
                _kicks[int(t)][frm][d][k] = off
KICKS = torch.tensor(_kicks, dtype=torch.int64)  # (8, 4, 2, 5, 2)

SPAWN_X = torch.tensor([0] + [P.spawn_x(t) for t in P.PieceType], dtype=torch.int64)
SPAWN_Y = torch.tensor([0] + [P.spawn_y(t) for t in P.PieceType], dtype=torch.int64)

# Shape ids for deduplicating placements by the cells they cover: two (piece, rot) pairs share an id
# when their cell sets are translations of each other. ANCHOR[piece, rot] = (dx, dy) of the lowest,
# then leftmost cell, so a placement's covered set is identified by (shape id, anchor cell).
_shape_ids: dict[tuple, int] = {}
_sid = [[0] * 4 for _ in range(8)]
_anchor = [[(0, 0)] * 4 for _ in range(8)]
for t in P.PieceType:
    for r in range(4):
        cs = sorted(P.cells(t, r), key=lambda c: (c[1], c[0]))
        ax, ay = cs[0]
        norm = tuple((x - ax, y - ay) for x, y in cs)
        _sid[int(t)][r] = _shape_ids.setdefault(norm, len(_shape_ids))
        _anchor[int(t)][r] = (ax, ay)
SHAPE_ID = torch.tensor(_sid, dtype=torch.int64)  # (8, 4)
ANCHOR = torch.tensor(_anchor, dtype=torch.int64)  # (8, 4, 2)

LINE_POINTS = torch.tensor(E.LINE_POINTS, dtype=torch.int64)
SPIN_FULL_POINTS = torch.tensor(list(E.SPIN_FULL_POINTS) + [800], dtype=torch.int64)  # n >= 4 -> 800
SPIN_MINI_POINTS = torch.tensor(E.SPIN_MINI_POINTS, dtype=torch.int64)
PERFECT_POINTS = torch.tensor(E.PERFECT_POINTS, dtype=torch.int64)

_cache: dict[tuple[str, torch.device], torch.Tensor] = {}


def on(name: str, device: torch.device) -> torch.Tensor:
    """The named table on `device`, cached."""
    key = (name, device)
    if key not in _cache:
        _cache[key] = globals()[name].to(device)
    return _cache[key]
