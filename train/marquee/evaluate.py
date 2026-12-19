"""Play the marquee planner in the reference simulator and measure how cleanly it spells the message.

    python -m train.marquee.evaluate --pieces 600 --seed 1

Accuracy is counted over rows that scroll off (each Zen clear removes 10 rows): the share of cells
that match the tape, and how many of those rows are perfect.
"""

from __future__ import annotations

import argparse
import time

from sim.reference import engine as E

from .font import Tape
from .planner import Planner, TilingPlanner, apply


def run(pieces: int, seed: int, beam: int, depth: int = 2, show: bool = True, spacing: int = 3) -> dict:
    tape = Tape(spacing=spacing)
    planner = TilingPlanner(tape) if beam == 0 else Planner(tape, beam=beam, depth=depth)
    rules = E.Rules(mode=E.Mode.ZEN, speed_level=1, seed=seed)
    s = E.new_game(rules)
    cells = good = rows = perfect = wrong = missing = band_good = band_cells = band_rows_ok = 0
    self_built: list[list[bool]] = []
    t0 = time.time()
    for i in range(pieces):
        before = s
        m = planner.choose(s)
        s = apply(s, m)
        if s.lines != before.lines:
            print(f"piece {i}: a row cleared, the text is now misaligned")
        if s.zen_clears > before.zen_clears:
            for y in range(E.ZEN_CLEAR_ROWS):
                target = tape.fill(y + E.ZEN_CLEAR_ROWS * before.zen_clears)
                # The removed rows are the bottom 10 of the board after the lock (before the shift).
                locked = E.place_cells(before.board, m.piece)
                row_ok = 0
                for x in range(E.WIDTH):
                    filled = bool(locked[y * E.WIDTH + x])
                    ok = filled == target[x]
                    row_ok += ok
                    wrong += filled and not target[x]
                    missing += target[x] and not filled
                self_built.append([bool(locked[y * E.WIDTH + x]) for x in range(E.WIDTH)])
                band = [bool(locked[y * E.WIDTH + x]) == target[x] for x in range(2, 7)]
                band_good += sum(band)
                band_cells += 5
                band_rows_ok += all(band)
                cells += E.WIDTH
                good += row_ok
                rows += 1
                perfect += row_ok == E.WIDTH
        if s.outcome is not None:
            print(f"game ended after {i + 1} pieces: {s.outcome}")
            break
    secs = time.time() - t0
    out = {"pieces": i + 1, "rows": rows, "cell_accuracy": good / cells if cells else None,
           "perfect_rows": perfect, "band_accuracy": band_good / band_cells if band_cells else None,
           "band_rows_ok": band_rows_ok, "wrong_fills": wrong, "missing_fills": missing, "zen_clears": s.zen_clears, "fallbacks": getattr(planner, "fallbacks", 0), "ms_per_piece": 1000 * secs / (i + 1)}
    out["built"] = self_built
    if show:
        print(view(s, tape))
    return out


def view(s: E.GameState, tape: Tape) -> str:
    """The board sideways (phone turned, top to the right): '#' filled, ' ' empty, 'x' wrong."""
    lines = []
    for x in range(E.WIDTH):
        row = []
        for y in range(E.VISIBLE + 2):
            filled = bool(s.board[y * E.WIDTH + x])
            want = tape.fill(y + E.ZEN_CLEAR_ROWS * s.zen_clears)[x]
            row.append("x" if filled and not want else "#" if filled else " ")
        lines.append("".join(row))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pieces", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--spacing", type=int, default=3)
    a = ap.parse_args()
    out = run(a.pieces, a.seed, a.beam, a.depth, show=False, spacing=a.spacing)
    built = out.pop("built")
    for start in range(0, len(built), 60):
        chunk = built[start:start + 60]
        print("\n".join("".join("." if r[x] else "#" for r in chunk) for x in range(E.WIDTH)).replace(".", " "))
        print("-" * 60)
    print(out)


if __name__ == "__main__":
    main()
