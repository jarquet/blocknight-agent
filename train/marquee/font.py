"""The marquee's message as a tape of board rows.

The letters are empty cells (gaps) in an otherwise filled stack. The text reads with the phone turned
on its side, top of the phone to the right: the board's columns become the text's lines (column 0 at
the top) and its rows run left to right, so Zen's 10-row clears scroll the text right to left.

Each glyph is 3 wide and 5 tall, in a stencil style: pieces can only rest on something below them,
so a counter enclosed by gaps (the inside of an O) could never be built. Each such letter has one
bridge cell in its left stroke that anchors the inside; tiling.py checks every letter can be built.
A glyph row (top to bottom) becomes board columns 2..6, and a glyph column becomes one board row. Column 9 is always empty, so no row is ever full and none clears.
"""

from __future__ import annotations

MESSAGE = "THE TETRIS IS DEAD. LONG LIVE THE TETRIS. "

GLYPHS: dict[str, tuple[str, ...]] = {
    "A": ('.#.', '..#', '###', '#.#', '#.#'),
    "D": ('##.', '#.#', '..#', '#.#', '##.'),
    "E": ('###', '...', '##.', '#..', '###'),
    "G": ('.##', '#..', '..#', '#.#', '.##'),
    "H": ("#.#", "#.#", "###", "#.#", "#.#"),
    "I": ("#", "#", "#", "#", "#"),
    "L": ("#..", "#..", "#..", "#..", "###"),
    "N": ('##.', '#.#', '..#', '#.#', '#.#'),
    "O": ('.#.', '#.#', '..#', '#.#', '.#.'),
    "R": ('##.', '..#', '##.', '#.#', '#.#'),
    "S": ('.##', '#..', '...', '..#', '##.'),
    "T": ("###", ".#.", ".#.", ".#.", ".#."),
    "V": ('#.#', '#.#', '..#', '#.#', '.#.'),
    ".": (".", ".", ".", ".", "#"),
    " ": ("..", "..", "..", "..", ".."),
}

WIDTH = 10
TEXT_TOP = 2   # board column of a glyph's top row
RAIL = 9       # always empty


def tape(message: str = MESSAGE, spacing: int = 3) -> list[tuple[bool, ...]]:
    """One entry per board row, bottom row first: True where the cell should be filled."""
    rows: list[tuple[bool, ...]] = []
    for ch in message:
        glyph = GLYPHS[ch]
        for gx in range(len(glyph[0])):
            rows.append(_row(lambda col: glyph[col][gx] == "#"))
        for _ in range(spacing):  # rows between characters
            rows.append(_row(lambda col: False))
    return rows


def _row(is_gap) -> tuple[bool, ...]:
    out = []
    for x in range(WIDTH):
        if x == RAIL:
            out.append(False)
        elif TEXT_TOP <= x < TEXT_TOP + 5:
            out.append(not is_gap(x - TEXT_TOP))
        else:
            out.append(True)
    return tuple(out)


class Tape:
    """The message repeated forever."""

    def __init__(self, message: str = MESSAGE, spacing: int = 3) -> None:
        self.rows = tape(message, spacing)

    def fill(self, row: int) -> tuple[bool, ...]:
        return self.rows[row % len(self.rows)]


def render_sideways(rows: list[tuple[bool, ...]]) -> str:
    """How the tape reads with the phone on its side: '#' a gap (lit letter), '.' filled."""
    return "\n".join("".join("." if r[x] else "#" for r in rows) for x in range(WIDTH))
