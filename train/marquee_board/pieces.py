"""Marquee Board's pieces: the seven tetrominoes plus five small ones (ADR 0011).

The small pieces finish the font's 1-cell strokes. SPLIT is two cells with a gap between, which lets a
piece rest on the stack outside a letter while its other cell holds up the letter's enclosed inside.
Cells are (x, y), y up, for rotation 0; the other rotations turn them clockwise.
"""

from __future__ import annotations

from sim.reference import pieces as P
from sim.reference.pieces import PieceType

SMALL: dict[str, tuple[tuple[int, int], ...]] = {
    "M": ((0, 0),),                       # monomino
    "D": ((0, 0), (1, 0)),                # domino
    "I3": ((0, 0), (1, 0), (2, 0)),       # straight tromino
    "V3": ((0, 0), (1, 0), (0, 1)),       # corner tromino
    "X": ((0, 0), (2, 0)),                # split: two cells, one apart
}

NAMES = [t.name for t in PieceType] + list(SMALL)


def _norm(cells) -> tuple[tuple[int, int], ...]:
    ax, ay = min(cells, key=lambda c: (c[1], c[0]))
    return tuple(sorted((x - ax, y - ay) for x, y in cells))


def orientations(name: str) -> list[tuple[tuple[int, int], ...]]:
    """The distinct fixed shapes of a piece, each anchored at its lowest-then-leftmost cell."""
    if name in SMALL:
        cells, out = list(SMALL[name]), []
        for _ in range(4):
            out.append(_norm(cells))
            cells = [(y, -x) for x, y in cells]
    else:
        out = [_norm(P.cells(PieceType[name], r)) for r in range(4)]
    return sorted(set(out))


SHAPES = {n: orientations(n) for n in NAMES}
ALL_SHAPES = sorted({s for v in SHAPES.values() for s in v})
