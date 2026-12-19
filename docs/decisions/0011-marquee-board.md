# 0011. Marquee Board: a bigger board and new pieces for readable letters

Date: 2026-12-19. Status: accepted.

## Context

The Zen marquee (ADR 0010) works, but a 3x5 stencil font on a 10-wide board is hard to read: two letters
show at a time and letters with an enclosed inside (O, D, A, R) are cut open. Jonathan asked for a new
game style in the Block Night API build only, "Marquee Board", with a larger playing area and new tile
shapes so letters like O and D can be shown. The F-Droid Block Night stays untouched.

## Decision

- **Board**: 20 columns by 40 visible rows (plus a 40-row buffer above), drawn in the same space as the
  normal 10x20 board, so cells are half the size.
- **Font**: a classic 5x7 font, read sideways as before (phone top to the right). Glyph rows become
  board columns 6..12; columns 0..5 and 13..18 are optional fill; column 19 stays empty so no row ever
  clears. Two empty-letter (filled) rows between characters. About five letters show at once.
- **Pieces**: the seven tetrominoes plus five small pieces: monomino (M), domino (D), straight and
  corner trominoes (I3, V3) and the **split** piece (X): two cells with one empty cell between them.
  Letters are gaps, so the inside of an O is a filled island surrounded by gaps; no connected piece can
  hold it up, since anything resting on the stack outside would have to fill the letter's stroke. The
  split rests on the stack outside the stroke and holds up the island across it. An exact-cover search
  (train/marquee_board/tiling.py) shows every letter of the message can be built by hard drops with the
  tetrominoes plus the split; the other small pieces make a random piece order easier to follow.
- **Scrolling**: as in Zen, a top-out removes rows at the bottom, here 7 (about one character), so the
  text moves a letter at a time. Nothing else ends the game.
- **Randomizer**: a 12-piece bag.
- The agent plays it with hard drops only (rotate and shift at the top, then drop), which ADR 0010
  found loses nothing for this task, and keeps the new engine, simulator and search small.

## Consequences

The agent's engine, simulator, encoder and network gain a board size and a piece set per game style;
the Zen and Marathon models keep the 10x40 board. The API reports the board's width and height.
