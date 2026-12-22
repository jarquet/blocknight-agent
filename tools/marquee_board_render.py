"""Draws one pass of the Marquee Board message as the phone built it, under the intended message.

Reads the agent log lines "Marquee Board rows N: ..." (MarqueeBoardAgent) between two times.

    python -m uv run --with pillow python tools/marquee_board_render.py agent.log out.png "2026-12-21 19:33:30" "2026-12-21 19:41" ["BLOCK NIGHT. "]
"""

import re
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, ".")
from train.marquee_board.font import HEIGHT, TEXT_TOP, Tape  # noqa: E402

LIT, RED, BLUE, BG = (250, 230, 160), (230, 60, 60), (110, 140, 220), (20, 20, 30)


def main() -> None:
    log, out, start, end = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    tape = (Tape(sys.argv[5]) if len(sys.argv) > 5 else Tape()).rows
    L = len(tape)
    built, frame = {}, [0, 0]
    for line in open(log, encoding="utf-8"):
        if not (start <= line[:23] < end):
            continue
        m = re.search(r"Marquee Board rows (\d+): (\S+)", line)
        if not m:
            continue
        for k, row in enumerate(m.group(2).split("/")):
            cells = [ch == "#" for ch in row]
            pad = (len(cells) - HEIGHT) // 2  # a framed model logs its frame columns too
            if pad:
                frame[0] += cells[0] + cells[-1]
                frame[1] += 2
            built[(int(m.group(1)) + k) % L] = cells[pad:pad + HEIGHT]
    cell, gap = 8, 24
    W = L * cell
    pic = Image.new("RGB", (W, 2 * HEIGHT * cell + 3 * gap), BG)
    d = ImageDraw.Draw(pic)
    right = total = 0
    for t in range(L):
        want = [tape[t][c] for c in range(TEXT_TOP, TEXT_TOP + HEIGHT)]
        for k in range(HEIGHT):
            box = lambda y: [t * cell, y, t * cell + cell - 2, y + cell - 2]  # noqa: E731
            if not want[k]:
                d.rectangle(box(gap + k * cell), fill=LIT)
            if t in built:
                b = built[t][k]
                col = LIT if not b and not want[k] else RED if b and not want[k] else BLUE if not b else None
                if col:
                    d.rectangle(box(2 * gap + HEIGHT * cell + k * cell), fill=col)
                right += b == want[k]
                total += 1
    d.text((4, 4), "intended: the lit cells are the gaps the letters are made of", fill=(220, 220, 220))
    d.text((4, gap + HEIGHT * cell + 4), "built on the S22: blue = a cell left empty that should be filled, red = a letter cell filled in",
           fill=(220, 220, 220))
    half = (L // 2) * cell
    img = Image.new("RGB", (half, 2 * pic.height), BG)
    img.paste(pic.crop((0, 0, half, pic.height)), (0, 0))
    img.paste(pic.crop((half, 0, W, pic.height)), (0, pic.height))
    img.resize((img.width * 2, img.height * 2), Image.NEAREST).save(out)
    print(f"tape rows seen {len(built)}/{L}; letter cells right {right}/{total} = {right / max(total, 1):.3f}"
          + (f"; frame cells filled {frame[0]}/{frame[1]} = {frame[0] / frame[1]:.3f}" if frame[1] else ""))


if __name__ == "__main__":
    main()
