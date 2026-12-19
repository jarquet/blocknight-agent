# 0010: Zen marquee

**Goal.** In Zen, build the stack so its empty cells spell "THE TETRIS IS DEAD. LONG LIVE THE TETRIS."
and Zen's 10-row clears scroll it like a marquee.

**Layout.** Read with the phone on its side (top of the phone to the right): board columns are the
text's lines and board rows run left to right, so each Zen clear moves the text 10 rows to the left.
Letters are gaps in a 5-cell band (columns 2-6), with filled margins (0-1, 7-8) and column 9 always
empty so no row ever clears and the text never shifts out of step. Three spacer rows between letters.

**Stencil font.** Pieces only rest on what is below them, so a counter fully enclosed by gaps (the
inside of an O) can never be built. Every such letter has one bridge cell in its left stroke, and I is a
plain bar. An exact tiling search (`train/marquee/tiling.py`) checks the whole message can be built.

**Planner.** For each move that puts no cell on a gap, count the band cells that could then never be
filled (sealed off, or untileable in the next 8 rows by tetrominoes that rest on something and can be
dropped in), and take the fewest, preferring the band over the margins and low over high. Margin cells
are optional: a hole outside the letters is cheap, and the margins absorb pieces the letters cannot use.

**Results** (simulator, 300 pieces, 6 seeds): about 87-89% of letter-band cells right, almost no letter
pixel wrongly filled. Given a free choice of piece each move it reaches 99.8%, so the gap is planning
around the random order, which is what the trained model is for. Tucks (sonic drop, then shift) scored
no better than plain drops, so the planner, the GPU simulator and the phone all use plain drops.
