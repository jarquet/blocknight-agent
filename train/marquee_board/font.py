"""Marquee Board's message as a tape of board rows (ADR 0011).

As on the Zen marquee (train/marquee), the letters are gaps in an otherwise filled stack, read with the
phone on its side, top of the phone to the right: board columns are the text's lines (column 0 at the
top) and board rows run left to right. The board is 20 wide; a classic 5x7 font sits in columns
TEXT_TOP..TEXT_TOP+6, columns either side are optional fill, and column RAIL stays empty so no row
ever clears. Enclosed parts (the inside of O, D, A, R) are islands that can only be held up by the
split piece (pieces.py), which bridges the letter's stroke.
"""

from __future__ import annotations

MESSAGE = "THE TETRIS IS DEAD. LONG LIVE THE TETRIS. "

GLYPHS: dict[str, tuple[str, ...]] = {
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "I": ("###", ".#.", ".#.", ".#.", ".#.", ".#.", "###"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    ".": (".", ".", ".", ".", ".", ".", "#"),
    "-": ("...", "...", "...", "###", "...", "...", "..."),
    " ": ("..",) * 7,
}

WIDTH = 20
HEIGHT = 7      # glyph rows = band columns
TEXT_TOP = 6    # board column of a glyph's top row
RAIL = 19       # always empty
SPACING = 2     # empty rows between characters


def tape(message: str = MESSAGE, spacing: int = SPACING) -> list[tuple[bool, ...]]:
    """One entry per board row, bottom row first: True where the cell should be filled."""
    rows: list[tuple[bool, ...]] = []
    for ch in message:
        glyph = GLYPHS[ch]
        for gx in range(len(glyph[0])):
            rows.append(_row(lambda r: glyph[r][gx] == "#"))
        for _ in range(spacing):
            rows.append(_row(lambda r: False))
    return rows


def _row(is_gap) -> tuple[bool, ...]:
    return tuple(False if x == RAIL else (not is_gap(x - TEXT_TOP)) if TEXT_TOP <= x < TEXT_TOP + HEIGHT else True
                 for x in range(WIDTH))


def in_band(x: int) -> bool:
    return TEXT_TOP <= x < TEXT_TOP + HEIGHT


def render_sideways(rows: list[tuple[bool, ...]], lo: int = TEXT_TOP - 1, hi: int = TEXT_TOP + HEIGHT + 1) -> str:
    """How the tape reads with the phone on its side: '#' a gap (lit letter), '.' filled."""
    return "\n".join("".join("." if r[x] else "#" for r in rows) for x in range(lo, hi))


class Tape:
    """The message repeated forever."""

    def __init__(self, message: str = MESSAGE, spacing: int = SPACING) -> None:
        self.rows = tape(message, spacing)

    def fill(self, row: int) -> tuple[bool, ...]:
        return self.rows[row % len(self.rows)]
