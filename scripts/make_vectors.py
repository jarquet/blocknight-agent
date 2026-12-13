"""Generate the shared JSON test vectors in testdata/vectors/ from the reference sim.

The reference sim matches Block Night's engine bit for bit (tests/test_oracle_parity.py), so these
vectors are ground truth for every other implementation: the batched sim here, and later the
phone-side code. Rerun after any rules change:  python scripts/make_vectors.py

Boards are written as row strings, top row first, `.` empty and a digit for the cell code.
Only rows 0..(highest occupied) are written; rows above are empty.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.engine import ActivePiece
from sim.reference.pieces import PieceType

OUT = Path(__file__).resolve().parent.parent / "testdata" / "vectors"


def parse(rows: list[str]) -> tuple[int, ...]:
    """Rows top first; the last string is row 0."""
    board = [0] * (E.WIDTH * E.HEIGHT)
    for i, text in enumerate(reversed(rows)):
        for x, ch in enumerate(text):
            board[i * E.WIDTH + x] = 0 if ch == "." else (8 if ch == "#" else int(ch))
    return tuple(board)


def show(board: tuple[int, ...]) -> list[str]:
    top = max((y for y in range(E.HEIGHT) if any(board[y * E.WIDTH:(y + 1) * E.WIDTH])), default=-1)
    return ["".join("." if board[y * E.WIDTH + x] == 0 else str(board[y * E.WIDTH + x]) for x in range(E.WIDTH))
            for y in range(top, -1, -1)]


def pose(p: ActivePiece | None):
    return None if p is None else {"piece": p.type.name, "rot": p.rot, "x": p.x, "y": p.y}


def game(board_rows: list[str], opening: str, mode=E.Mode.ZEN, hold=True, speed=1) -> E.GameState:
    rules = E.Rules(mode=mode, speed_level=speed, allow_hold=hold, seed=12345,
                    opening=tuple(PieceType[c] for c in opening), initial_board=parse(board_rows),
                    objective_lines=40 if mode is E.Mode.SPRINT else None)
    return E.new_game(rules)


def rules_json(s: E.GameState, board_rows: list[str]) -> dict:
    r = s.rules
    return {"mode": r.mode.name, "speed": r.speed_level, "hold": r.allow_hold, "seed": r.seed,
            "opening": "".join(t.name for t in r.opening), "board": board_rows}


def summary(s: E.GameState) -> dict:
    return {"active": pose(s.active), "hold": s.hold.name if s.hold else None, "hold_used": s.hold_used,
            "next_index": s.next_index, "score": s.score, "lines": s.lines, "combo": s.combo,
            "b2b": s.back_to_back, "zen_clears": s.zen_clears, "tspins": s.tspins,
            "perfect_clears": s.perfect_clears, "outcome": E.outcome_code(s.outcome),
            "board": show(s.board)}


BOARDS = {
    "empty": [],
    "jagged": ["..........", "3........7", "33.....777", "333.4.5777", "3334455.77"],
    "well": ["1111111.11", "2222222.22", "3333333.33", "4444444.44"],
    "tall": [".1........"] * 2 + ["11.1111111"] * 15,
}


def placement_vectors() -> list[dict]:
    out = []
    for name, rows in BOARDS.items():
        for t in PieceType:
            s = game(rows, t.name + "TI")
            items = []
            for pl in PL.hard_drop_placements(s):
                a = PL.afterstate(s, pl)
                items.append({"path": pl.path, "hold": pl.hold, "final": pose(pl.piece),
                              "last_was_rotation": pl.last_was_rotation, "last_kick": pl.last_kick,
                              "lines_cleared": a.lines_cleared, "topped_out": a.topped_out,
                              "after": summary(a.state)})
            out.append({"name": f"{name}-{t.name}", "rules": rules_json(s, rows), "start": summary(s),
                        "placements": items})
    return out


ROTATION_BOARDS = {
    "open": [],
    "left-wall": [],
    "right-wall": [],
    "floor": [],
    "overhang": ["##..######", "#....#####", "#...######", "##.#######"],
    "pit": ["###...####", "###...####", "###...####"],
}


def rotation_vectors() -> list[dict]:
    """Every piece x rotation x direction, at poses that need each kick test."""
    out = []
    for name, rows in ROTATION_BOARDS.items():
        board = parse(rows)
        for t in PieceType:
            for rot in range(4):
                for x, y in _poses(name, t, rot, board):
                    p = ActivePiece(t, rot, x, y)
                    if not E.can_place_piece(board, p):
                        continue
                    for direction in (1, -1):
                        res = E.try_rotate(board, p, direction)
                        out.append({"board_name": name, "board": rows, "from": pose(p),
                                    "direction": "cw" if direction == 1 else "ccw",
                                    "to": pose(res[0]) if res else None, "kick": res[1] if res else None})
    return out


def _poses(name, t, rot, board):
    if name == "open":
        return [(3, 10)]
    if name == "left-wall":
        return [(-2, 10), (-1, 10), (0, 10)]
    if name == "right-wall":
        return [(6, 10), (7, 10), (8, 10)]
    if name == "floor":
        return [(3, -2), (3, -1), (3, 0)]
    # Overhang and pit: every pose in the hole area that fits.
    return [(x, y) for x in range(-2, 9) for y in range(-2, 5)]


def spin_vectors() -> list[dict]:
    """T-spins found by search: seeded random stacks with overhangs, every T placement reachable by
    the full BFS, kept when it scores as a spin. Collects up to 4 of each (kind, lines) pair."""
    import random

    r = random.Random(7)
    want = {("FULL", 0): 4, ("FULL", 1): 4, ("FULL", 2): 4, ("FULL", 3): 4, ("MINI", 0): 4, ("MINI", 1): 4,
            ("MINI", 2): 4}
    crafted = [
        [".1........", "1...111111", "11.1111111"],  # TSD under an overhang
        ["..........", ".1........", "..........", "1.11111111", "1..1111111", "1.11111111"],  # TST, kick 4
    ]
    out = []
    for attempt in range(20000):
        if not any(want.values()):
            break
        rows = []
        for _ in range(r.randint(2, 6)):
            row = [str(r.randint(1, 7))] * E.WIDTH
            for _ in range(r.randint(1, 3)):
                row[r.randrange(E.WIDTH)] = "."
            rows.append("".join(row))
        top = ["."] * E.WIDTH
        for _ in range(r.randint(1, 3)):
            top[r.randrange(E.WIDTH)] = str(r.randint(1, 7))
        rows = ["".join(top)] + rows
        if attempt < len(crafted):
            rows = crafted[attempt]
        s = game(rows, "TIOL")
        for pl in PL.find_placements(s):
            if pl.hold or not pl.last_was_rotation:
                continue
            spin = E.detect_spin(s.board, pl.piece, True, pl.last_kick)
            if spin is E.SpinKind.NONE:
                continue
            a = PL.afterstate(s, pl)
            key = (spin.name, a.lines_cleared)
            if want.get(key, 0) <= 0:
                continue
            want[key] -= 1
            if attempt < len(crafted):
                want[key] = max(want[key], 0)
            out.append({"name": f"{spin.name.lower()}-{a.lines_cleared}-{len(out)}", "rules": rules_json(s, rows),
                        "start": summary(s), "path": pl.path, "final": pose(pl.piece), "last_kick": pl.last_kick,
                        "spin": spin.name, "lines_cleared": a.lines_cleared, "after": summary(a.state)})
            if attempt >= len(crafted):
                break
    return out


def topout_vectors() -> list[dict]:
    stacked = ["1111111.11"] * 20
    out = []
    for mode in (E.Mode.ZEN, E.Mode.MARATHON):
        # Lock out: lock a piece entirely above the visible area.
        s = game(stacked, "OOTI", mode=mode)
        pl = next(p for p in PL.hard_drop_placements(s) if not p.hold)
        a = PL.afterstate(s, pl)
        out.append({"name": f"lock-out-{mode.name}", "rules": rules_json(s, stacked), "start": summary(s),
                    "path": pl.path, "final": pose(pl.piece), "topped_out": a.topped_out, "after": summary(a.state)})
        # Block out at spawn: the spawn area itself is filled.
        full = ["1111111111"] * 2 + ["111.111111"] * 19
        s = game(full, "TIOL", mode=mode)
        out.append({"name": f"block-out-{mode.name}", "rules": rules_json(s, full), "after": summary(s)})
    # Hold swap into a blocked spawn: a real loss, even in Zen.
    s = game(["1111111.11"] * 18, "IOTL", mode=E.Mode.ZEN)
    s = PL.afterstate(s, next(p for p in PL.hard_drop_placements(s) if p.hold)).state  # I goes to hold
    s = replace(s, board=parse(["11.1111111"] * 2 + ["1111111.11"] * 19))
    swapped = E.hold_now(s)
    out.append({"name": "hold-block-out-ZEN", "note": "board replaced before hold; hold=I, active O",
                "before": summary(s), "after": summary(swapped) if swapped else None})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"placements.json": placement_vectors(), "rotations.json": rotation_vectors(),
             "spins.json": spin_vectors(), "topout.json": topout_vectors()}
    for name, data in files.items():
        (OUT / name).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(name, len(data))


if __name__ == "__main__":
    main()
