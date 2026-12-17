"""Hand-crafted afterstate features for the linear baseline (batched, torch).

Computed on the visible 10x20 field plus anything stacked above it. Features follow the classic
falling-block evaluation literature (Dellacherie, Thiery & Scherrer's BCTS set):

    0 landing_height   height of the placed piece (mean of its cell rows, 1-based)
    1 eroded_cells     rows cleared x cells of the placed piece in those rows
    2 row_transitions  filled/empty changes along each row, walls count as filled
    3 col_transitions  filled/empty changes down each column, floor counts as filled
    4 holes            empty cells with a filled cell somewhere above
    5 wells            sum over wells of 1 + 2 + ... + depth
    6 hole_depth       filled cells above each hole, summed
    7 rows_with_holes  rows that contain at least one hole
    8 aggregate_height sum of column heights
    9 bumpiness        sum of |height differences| of neighbouring columns
   10 max_height       tallest column
   11 lines            lines cleared by this placement
   12 topped_out       1 if this placement locked out (Zen wipes 10 rows) or lost the game
"""

from __future__ import annotations

import torch

from sim.vectorized import env as V

NAMES = ("landing_height", "eroded_cells", "row_transitions", "col_transitions", "holes", "wells",
         "hole_depth", "rows_with_holes", "aggregate_height", "bumpiness", "max_height", "lines",
         "topped_out")
F = len(NAMES)
FIELD_ROWS = 24  # rows 0..23: the visible 20 plus spawn headroom; nothing legal stacks higher


def board_features(occ: torch.Tensor) -> torch.Tensor:
    """occ (N, R, W) bool, row 0 at the bottom -> (N, 10) float: features 2..10 plus padding."""
    n, r, w = occ.shape
    o = occ.to(torch.int8)
    rows_idx = torch.arange(1, r + 1, device=occ.device).view(1, r, 1)
    heights = (occ * rows_idx).amax(1)  # (N, W)

    # Row transitions: pad with filled walls left and right; only rows up to the highest block count.
    padded = torch.nn.functional.pad(o, (1, 1), value=1)
    row_tr = (padded[:, :, 1:] != padded[:, :, :-1]).sum(2)  # (N, R)
    top = heights.amax(1, keepdim=True)  # (N, 1)
    in_stack = torch.arange(1, r + 1, device=occ.device).view(1, r) <= top
    row_transitions = (row_tr * in_stack).sum(1)

    # Column transitions: floor counts as filled; the open top does not count.
    floor = torch.ones(n, 1, w, dtype=torch.int8, device=occ.device)
    col = torch.cat([floor, o], 1)
    col_transitions = (col[:, 1:] != col[:, :-1]).sum((1, 2))

    filled_above = o.flip(1).cumsum(1).flip(1) - o  # filled cells strictly above, per cell
    hole = (~occ) & (filled_above > 0)
    holes = hole.sum((1, 2))
    hole_depth = (filled_above * hole).sum((1, 2))
    rows_with_holes = hole.any(2).sum(1)

    # Wells: empty cells whose left and right neighbours (or walls) are filled. Each vertical run of
    # well cells of depth d contributes 1 + 2 + ... + d; scanning top-down, a cell's term is its depth
    # within the run, i.e. its distance below the last non-well cell above it.
    left = torch.nn.functional.pad(o, (1, 0), value=1)[:, :, :-1]
    right = torch.nn.functional.pad(o, (0, 1), value=1)[:, :, 1:]
    well = ((o == 0) & (left == 1) & (right == 1)).flip(1)  # row 0 = top
    depth_idx = torch.arange(r, device=occ.device).view(1, r, 1)
    last_break = torch.cummax(torch.where(well, -1, depth_idx), dim=1).values
    wells = ((depth_idx - last_break) * well).sum((1, 2))

    aggregate = heights.sum(1)
    bump = (heights[:, 1:] - heights[:, :-1]).abs().sum(1)
    maxh = heights.amax(1)
    return torch.stack([row_transitions, col_transitions, holes, wells, hole_depth, rows_with_holes,
                        aggregate, bump, maxh], 1).float()


def afterstate_features(before: V.Batch, aft: V.Afterstates) -> torch.Tensor:
    """(K, F) features of each valid afterstate (see env.valid_afterstates)."""
    from sim.vectorized.tables import on  # noqa: PLC0415

    pre, after, game = aft.pre, aft.after, aft.game
    lines = (after.lines - before.lines[game]).float()
    cells = on("CELLS", pre.device)[pre.piece, pre.rot & 3]  # (K, 4, 2)

    cy = pre.y.unsqueeze(1) + cells[..., 1]
    landing = cy.float().mean(1) + 1.0
    # Eroded cells: piece cells lying in rows that the piece completes.
    occ = pre.board != 0  # (K, H, W), before locking
    yy = cy.clamp(0, V.H - 1)
    covered = torch.zeros(pre.n, V.H, dtype=torch.int64, device=pre.device)
    covered.scatter_add_(1, yy, torch.ones_like(yy))
    full = (covered == (~occ).sum(2)) & (covered > 0)
    eroded = lines * full.gather(1, yy).sum(1).float()
    topped = ((after.zen_clears > before.zen_clears[game]) | (after.outcome >= 10)).float()
    bf = board_features(after.board[:, :FIELD_ROWS] != 0)
    return torch.cat([landing.unsqueeze(1), eroded.unsqueeze(1), bf, lines.unsqueeze(1), topped.unsqueeze(1)], 1)
