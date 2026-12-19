"""Can the cells still to fill be covered by Marquee Board's pieces? A depth-first exact-cover check.

Like train/marquee/tiling.py, generalized to any width and piece set: every piece must rest on the
floor or a filled cell, and reach its cells by falling straight down.
"""

from __future__ import annotations

from train.marquee_board.font import WIDTH
from train.marquee_board.pieces import ALL_SHAPES


class Budget(Exception):
    pass


def tileable(filled: set[tuple[int, int]], want, y0: int, y1: int, budget: int = 20000, skips: int = 0,
             optional=lambda x, y: False, shapes=ALL_SHAPES, width: int = WIDTH) -> bool | None:
    todo = sorted(((x, y) for y in range(y0, y1) for x in range(width) if want(x, y) and (x, y) not in filled),
                  key=lambda c: (c[1], c[0]))
    if not todo:
        return True
    taken = set(filled)
    colmax = [max((y for (cx, y) in filled if cx == x), default=-1) for x in range(width)]
    count = [0]

    def free(x: int, y: int) -> bool:
        return 0 <= x < width and y >= 0 and (x, y) not in taken and want(x, y)

    def solve(i: int, left: int) -> bool:
        while i < len(todo) and todo[i] in taken:
            i += 1
        if i == len(todo):
            return True
        count[0] += 1
        if count[0] > budget:
            raise Budget
        cx, cy = todo[i]
        for shape in shapes:
            cells = [(cx + dx, cy + dy) for dx, dy in shape]
            if not all(free(x, y) for x, y in cells):
                continue
            if not any(y == 0 or ((x, y - 1) in taken and (x, y - 1) not in cells) for x, y in cells):
                continue
            if not all(y > colmax[x] for x, y in cells):
                continue
            taken.update(cells)
            if solve(i + 1, left):
                return True
            taken.difference_update(cells)
        if optional(cx, cy):
            if solve(i + 1, left):
                return True
        elif left > 0 and solve(i + 1, left - 1):
            return True
        return False

    try:
        return solve(0, skips)
    except Budget:
        return None
