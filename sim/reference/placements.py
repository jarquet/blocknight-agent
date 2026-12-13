"""Placement enumeration and afterstates.

Two enumerators:

* `find_placements` is a full BFS over shifts, rotations, and single-row drops. It mirrors
  Block Night's own solver (`core/search/Placements.kt`), so it includes tucks and spins.
  By default our dedup key is the exact (rot, x, y). Kotlin's `finalKey` ORs a sign-extended
  x and y, so a negative coordinate can merge distinct finals; pass `kotlin_compat=True` to
  reproduce that exactly (the oracle parity tests do).
* `hard_drop_placements` returns only what the phone's button controller performs: optional
  hold, then 0–2 rotations at the spawn height, then shifts, then a hard drop. This is the
  agent's action set (see docs/decisions/0002-simulator-design.md).

Paths use Block Night's tokens: `L`/`R` shift, `c`/`w` rotate CW/CCW, `D` down one row. A
leading `H` means hold first. A trailing hard drop is implied for `hard_drop_placements`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import engine as E
from . import pieces as P
from .engine import ActivePiece, GameState


@dataclass(frozen=True)
class Placement:
    hold: bool
    path: str
    piece: ActivePiece  # final resting position (grounded)
    last_was_rotation: bool
    last_kick: int


def _final_key(p: ActivePiece, kotlin_compat: bool):
    if kotlin_compat:
        # Python's ints OR like Kotlin's signed Longs: (rot shl 16) or (x shl 8) or y.
        return ((p.rot & 3) << 16) | (p.x << 8) | p.y
    return (p.rot, p.x, p.y)


def _bfs(state: GameState, hold: bool, kotlin_compat: bool = False) -> list[Placement]:
    board = state.board
    start = state.active
    nodes: list[tuple[ActivePiece, int, str, bool, int]] = [(start, -1, "", state.last_was_rotation, state.last_kick)]
    visited = {(start.rot, start.x, start.y)}
    seen_final: set = set()
    results: list[Placement] = []
    head = 0
    while head < len(nodes):
        index = head
        head += 1
        piece, _, _, last_rot, last_kick = nodes[index]
        if E.is_grounded(board, piece):
            key = _final_key(piece, kotlin_compat)
            if key not in seen_final:
                seen_final.add(key)
                results.append(Placement(hold, _path(nodes, index), piece, last_rot, last_kick))
        candidates = []
        moved = E.try_shift(board, piece, -1)
        if moved:
            candidates.append((moved, "L", False, -1))
        moved = E.try_shift(board, piece, 1)
        if moved:
            candidates.append((moved, "R", False, -1))
        rot = E.try_rotate(board, piece, 1)
        if rot:
            candidates.append((rot[0], "c", True, rot[1]))
        rot = E.try_rotate(board, piece, -1)
        if rot:
            candidates.append((rot[0], "w", True, rot[1]))
        down = replace(piece, y=piece.y - 1)
        if E.can_place_piece(board, down):
            candidates.append((down, "D", False, -1))
        for cand, token, rotated, kick in candidates:
            key = (cand.rot, cand.x, cand.y)
            if key not in visited:
                visited.add(key)
                nodes.append((cand, index, token, rotated, kick))
    return results


def _path(nodes, index: int) -> str:
    out = []
    while index > 0:
        out.append(nodes[index][2])
        index = nodes[index][1]
    return "".join(reversed(out))


def find_placements(state: GameState, kotlin_compat: bool = False) -> list[Placement]:
    """All grounded positions reachable without gravity, for the current piece and (if allowed) after hold."""
    if state.active is None:
        return []
    out = _bfs(state, hold=False, kotlin_compat=kotlin_compat)
    after = E.hold_now(state)
    if after is not None and after.active is not None and after.outcome is None:
        out += _bfs(after, hold=True, kotlin_compat=kotlin_compat)
    return out


ROTATION_SEQUENCES = ("", "c", "cc", "w")


def hard_drop_placements(state: GameState) -> list[Placement]:
    """Placements reachable by: [hold] → rotations at spawn → shifts → hard drop.

    Deduplicated by the set of cells the piece ends up covering (so I/S/Z rotations 0 and 2,
    which can cover the same cells, appear once), keeping the first path found. Ordered by hold,
    then rotation sequence, then x ascending.
    """
    if state.active is None:
        return []
    out: list[Placement] = []
    out += _hard_drop_from(state, hold=False)
    after = E.hold_now(state)
    if after is not None and after.active is not None and after.outcome is None:
        out += _hard_drop_from(after, hold=True)
    return out


def _hard_drop_from(state: GameState, hold: bool) -> list[Placement]:
    board = state.board
    seen: set[frozenset[tuple[int, int]]] = set()
    found: list[tuple[int, int, Placement]] = []
    for seq_index, seq in enumerate(ROTATION_SEQUENCES):
        s: GameState | None = state
        for token in seq:
            s = E.rotate_step(s, 1 if token == "c" else -1) if s is not None else None
        if s is None:
            continue
        rotated = s.active
        # Walk left and right from the rotated position, collecting every reachable column.
        columns = [(rotated, "", s.last_was_rotation, s.last_kick)]
        for dx, token in ((-1, "L"), (1, "R")):
            p, path = rotated, ""
            while True:
                moved = E.try_shift(board, p, dx)
                if moved is None:
                    break
                p, path = moved, path + token
                columns.append((p, path, False, -1))
        for p, shifts, last_rot, last_kick in columns:
            rows = E.drop_distance(board, p)
            final = replace(p, y=p.y - rows)
            if rows > 0:
                last_rot, last_kick = False, -1
            key = frozenset((final.x + dx, final.y + dy) for dx, dy in P.cells(final.type, final.rot))
            if key in seen:
                continue
            seen.add(key)
            prefix = "H" if hold else ""
            found.append((seq_index, final.x, Placement(hold, prefix + seq + shifts, final, last_rot, last_kick)))
    found.sort(key=lambda t: (t[0], t[1]))
    return [pl for _, _, pl in found]


def apply_placement(state: GameState, placement: Placement) -> GameState:
    """Move the piece to the placement's final position (step mode), without locking."""
    s = E.hold_now(state) if placement.hold else state
    if s is None:
        raise ValueError("hold not allowed here")
    return replace(s, active=placement.piece, last_was_rotation=placement.last_was_rotation,
                   last_kick=placement.last_kick)


@dataclass(frozen=True)
class Afterstate:
    board: tuple[int, ...]  # after line clears (and a Zen clear, in Zen mode)
    lines_cleared: int
    topped_out: bool        # lock-out, or a Zen clear triggered by this lock
    state: GameState        # full state after lock_and_spawn (next piece active)


def afterstate(state: GameState, placement: Placement) -> Afterstate:
    """Lock the placement and spawn the next piece (Engine.lockAndSpawn)."""
    moved = apply_placement(state, placement)
    nxt = E.lock_and_spawn(moved)
    lines = nxt.lines - state.lines
    topped = nxt.zen_clears > state.zen_clears or (nxt.outcome is not None and nxt.outcome != E.OUTCOME_WON)
    return Afterstate(nxt.board, lines, topped, nxt)
