"""Tetromino shapes, SRS kicks, and spawn positions (rules spec §2–3).

Mirrors `core/model/Piece.kt`. Coordinates are offsets from the bottom-left of the piece's
bounding box, with y pointing up.
"""

from __future__ import annotations

from enum import IntEnum


class PieceType(IntEnum):
    """Value is the board cell code (stable across Block Night versions)."""

    I = 1  # noqa: E741
    O = 2
    T = 3
    S = 4
    Z = 5
    J = 6
    L = 7


PIECE_ORDER: tuple[PieceType, ...] = tuple(PieceType)  # I, O, T, S, Z, J, L (enum order)

_SPAWN_3X3 = {
    PieceType.T: (".X.", "XXX", "..."),
    PieceType.S: (".XX", "XX.", "..."),
    PieceType.Z: ("XX.", ".XX", "..."),
    PieceType.J: ("X..", "XXX", "..."),
    PieceType.L: ("..X", "XXX", "..."),
}

_I_STATES = (
    ((0, 1), (1, 1), (2, 1), (3, 1)),
    ((2, 0), (2, 1), (2, 2), (2, 3)),
    ((0, 2), (1, 2), (2, 2), (3, 2)),
    ((1, 0), (1, 1), (1, 2), (1, 3)),
)


def _parse(rows: tuple[str, ...]) -> list[tuple[int, int]]:
    return [(col, 2 - row) for row, text in enumerate(rows) for col, ch in enumerate(text) if ch == "X"]


def _build_shapes() -> dict[PieceType, tuple[tuple[tuple[int, int], ...], ...]]:
    shapes = {}
    for t in PieceType:
        if t is PieceType.O:
            cells = ((0, 0), (1, 0), (0, 1), (1, 1))
            shapes[t] = (cells,) * 4
        elif t is PieceType.I:
            shapes[t] = _I_STATES
        else:
            state = _parse(_SPAWN_3X3[t])
            rots = []
            for _ in range(4):
                rots.append(tuple(state))
                # Clockwise about the box centre (1, 1): (dx, dy) -> (dy, -dx).
                state = [(y, 2 - x) for x, y in state]
            shapes[t] = tuple(rots)
    return shapes


SHAPES = _build_shapes()


def cells(piece: PieceType, rot: int) -> tuple[tuple[int, int], ...]:
    return SHAPES[piece][rot & 3]


def spawn_x(piece: PieceType) -> int:
    return 4 if piece is PieceType.O else 3


def spawn_y(piece: PieceType) -> int:
    return 20 if piece is PieceType.O else 19


def _table(*rows: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    return tuple(rows)


_ZERO_R = _table((0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2))
_R_ZERO = _table((0, 0), (1, 0), (1, -1), (0, 2), (1, 2))
_TWO_L = _table((0, 0), (1, 0), (1, 1), (0, -2), (1, -2))
_L_ZERO = _table((0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2))

JLSTZ_KICKS = {
    (0, 1): _ZERO_R, (2, 1): _ZERO_R,
    (1, 0): _R_ZERO, (1, 2): _R_ZERO,
    (2, 3): _TWO_L, (0, 3): _TWO_L,
    (3, 2): _L_ZERO, (3, 0): _L_ZERO,
}

I_KICKS = {
    (0, 1): _table((0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)),
    (1, 0): _table((0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)),
    (1, 2): _table((0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)),
    (2, 1): _table((0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)),
    (2, 3): _table((0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)),
    (3, 2): _table((0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)),
    (3, 0): _table((0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)),
    (0, 3): _table((0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)),
}


def kicks(piece: PieceType, frm: int, to: int) -> tuple[tuple[int, int], ...]:
    if piece is PieceType.O:
        raise ValueError("O does not rotate")
    table = I_KICKS if piece is PieceType.I else JLSTZ_KICKS
    return table[(frm & 3, to & 3)]
