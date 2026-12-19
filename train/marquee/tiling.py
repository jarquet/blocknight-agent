"""Can the cells still to fill be covered by tetrominoes? A depth-first exact-cover check.

The planner only keeps placements after which the cells that should be filled (in a window of rows above
the lowest unfilled one) can still be tiled by some sequence of tetrominoes, each resting on something.
The piece order is free here: with hold, the preview and the room the margins give, the real random
order can usually follow one of the tilings.
"""

from __future__ import annotations

from sim.reference import pieces as P
from sim.reference.pieces import PieceType

W = 10
TUCKS = (0,)  # (0, -1, 1, -2, 2) with tucks


def _shapes() -> list[tuple[tuple[int, int], ...]]:
    out = set()
    for t in PieceType:
        for r in range(4):
            cells = P.cells(t, r)
            ax, ay = min(cells, key=lambda c: (c[1], c[0]))
            out.add(tuple(sorted((x - ax, y - ay) for x, y in cells)))
    return sorted(out)


SHAPES = _shapes()  # the 19 fixed tetrominoes, anchored at their lowest-then-leftmost cell


class Budget(Exception):
    pass


def tileable(filled: set[tuple[int, int]], want, y0: int, y1: int, budget: int = 4000, skips: int = 0,
             optional=lambda x, y: False) -> bool | None:
    """True if every cell in rows y0..y1-1 with want(x, y) and not in `filled` can be covered.

    Pieces may stick out above y1 onto cells that should be filled. `want(x, y)` says whether a cell
    should be filled. Up to `skips` cells may be left empty for good, and any `optional(x, y)` cell
    for free. None when the search ran out of budget.
    """
    todo = sorted(((x, y) for y in range(y0, y1) for x in range(W) if want(x, y) and (x, y) not in filled),
                  key=lambda c: (c[1], c[0]))
    if not todo:
        return True
    taken = set(filled)
    count = [0]
    # A piece reaches its cells by falling straight down or, at the bottom, sliding up to 2 columns
    # sideways (a tuck). Cells already on the board block the fall; cells this search adds lie below.
    colmax = [max((y for (cx, y) in filled if cx == x), default=-1) for x in range(W)]

    def reachable(cells) -> bool:
        for dx in TUCKS:
            if not all(0 <= x + dx < W and y > colmax[x + dx] for x, y in cells):
                continue
            step = 1 if dx > 0 else -1
            if all(all((x + k, y) not in taken for x, y in cells) for k in range(dx, 0, -step)):
                return True
        return False

    def free(x: int, y: int) -> bool:
        return 0 <= x < W and y >= 0 and (x, y) not in taken and want(x, y)

    def solve(i: int, left: int = skips) -> bool:
        while i < len(todo) and todo[i] in taken:
            i += 1
        if i == len(todo):
            return True
        count[0] += 1
        if count[0] > budget:
            raise Budget
        cx, cy = todo[i]
        for shape in SHAPES:
            cells = [(cx + dx, cy + dy) for dx, dy in shape]
            if not all(free(x, y) for x, y in cells):
                continue
            # It must rest on something: the floor or a filled cell under one of its cells.
            if not any(y == 0 or ((x, y - 1) in taken and (x, y - 1) not in cells) for x, y in cells):
                continue
            if not reachable(cells):
                continue
            taken.update(cells)
            if solve(i + 1, left):
                return True
            taken.difference_update(cells)
        if optional(cx, cy):
            if solve(i + 1, left):
                return True
        elif left > 0:
            # Leave this cell empty: it becomes a wrong gap, and nothing may rest on it.
            if solve(i + 1, left - 1):
                return True
        return False

    try:
        return solve(0)
    except Budget:
        return None


def defects(filled: set[tuple[int, int]], want, y0: int, y1: int, most: int = 3, budget: int = 2000,
            optional=lambda x, y: False) -> int:
    """The fewest cells in the window that must stay empty, up to `most` (most + 1 means more, or unknown)."""
    for k in range(most + 1):
        if tileable(filled, want, y0, y1, budget, skips=k, optional=optional):
            return k
    return most + 1
