"""A search planner that builds the marquee in Zen: it fills the tape's filled cells and leaves its gaps.

Moves are what the phone can send in one go: [hold], rotations and shifts at the spawn height, then
optionally a sonic drop followed by up to MAX_TUCK more shifts or rotations (each followed by a sonic
drop), then a hard drop. The tuck lets a piece slide under an overhang. MAX_TUCK is 0: tucks measured
no better than plain drops (ADR 0010), and plain drops are what the GPU simulator and the phone use.

Path tokens: H hold, c/w rotate, L/R shift, S sonic drop; a hard drop is implied at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from sim.reference import engine as E
from sim.reference import pieces as P
from sim.reference.engine import ActivePiece, GameState

from .font import TEXT_TOP, Tape
from .tiling import TUCKS, defects

MAX_TUCK = 0
W = E.WIDTH


@dataclass(frozen=True)
class Move:
    path: str
    piece: ActivePiece  # where it locks


def _sonic(board, p: ActivePiece) -> ActivePiece:
    return replace(p, y=p.y - E.drop_distance(board, p))


def moves(state: GameState) -> list[Move]:
    out: list[Move] = []
    seen: set[frozenset] = set()
    out += _moves_from(state, "", seen)
    after = E.hold_now(state)
    if after is not None and after.active is not None and after.outcome is None:
        out += _moves_from(after, "H", seen)
    return out


def _moves_from(state: GameState, prefix: str, seen: set) -> list[Move]:
    board = state.board
    found: list[Move] = []

    def add(path: str, p: ActivePiece) -> None:
        key = (p.type, frozenset((p.x + dx, p.y + dy) for dx, dy in P.cells(p.type, p.rot)))
        if key not in seen:
            seen.add(key)
            found.append(Move(prefix + path, p))

    for seq in ("", "c", "cc", "w"):
        p = state.active
        ok = True
        for t in seq:
            r = E.try_rotate(board, p, 1 if t == "c" else -1)
            if r is None:
                ok = False
                break
            p = r[0]
        if not ok:
            continue
        columns = [(p, "")]
        for dx, tok in ((-1, "L"), (1, "R")):
            q, path = p, ""
            while (q := E.try_shift(board, q, dx)) is not None:
                path += tok
                columns.append((q, path))
        for q, path in columns:
            landed = _sonic(board, q)
            add(seq + path, landed)
            # Tucks: from the sonic-dropped position, more moves, each followed by a sonic drop.
            frontier = [(landed, seq + path + "S")]
            visited = {(landed.rot, landed.x, landed.y)}
            for _ in range(MAX_TUCK):
                nxt = []
                for node, npath in frontier:
                    for tok in "LRcw":
                        if tok in "LR":
                            m = E.try_shift(board, node, -1 if tok == "L" else 1)
                        else:
                            r = E.try_rotate(board, node, 1 if tok == "c" else -1)
                            m = r[0] if r else None
                        if m is None:
                            continue
                        m = _sonic(board, m)
                        k = (m.rot, m.x, m.y)
                        if k in visited:
                            continue
                        visited.add(k)
                        add(npath + tok, m)
                        nxt.append((m, npath + tok + "S"))
                frontier = nxt
    # A trailing S before the implied hard drop is pointless; tidy paths.
    return [Move(m.path.rstrip("S"), m.piece) for m in found]


@dataclass
class Weights:
    wrong: float = 1000.0      # a piece cell on a letter gap
    sealed: float = 300.0      # a cell that should be filled but can never be reached again
    covered: float = 12.0      # a to-fill cell with something above it (needs a tuck later)
    height: float = 2          # per squared row above the letter band's lowest unfilled cell
    margin_height: float = 0.3  # the same for the margins, which may run ahead
    pocket: float = 150.0      # per cell a closed pocket cannot fit (size not a multiple of 4)
    bumpy: float = 3.0         # unevenness of the letter band's fill frontier


class Planner:
    """The first, heuristic planner; TilingPlanner below is better and is the one used."""

    def __init__(self, tape: Tape | None = None, weights: Weights | None = None, beam: int = 6,
                 depth: int = 2) -> None:
        self.tape = tape or Tape()
        self.w = weights or Weights()
        self.beam = beam
        self.depth = depth

    def target(self, state: GameState, y: int) -> tuple[bool, ...]:
        return self.tape.fill(y + E.ZEN_CLEAR_ROWS * state.zen_clears)

    def score(self, state: GameState, board, p: ActivePiece) -> float:
        w = self.w
        s = 0.0
        cells = [(p.x + dx, p.y + dy) for dx, dy in P.cells(p.type, p.rot)]
        top = E.VISIBLE + 4
        fill = [self.target(state, y) for y in range(top)]
        base = self._frontier_low(fill, state.board)
        for x, y in cells:
            if y >= top or not fill[y][x]:
                s += w.wrong
            band = TEXT_TOP <= x < TEXT_TOP + 5
            s += (w.height if band else w.margin_height) * max(0, y - base) ** 2
        # Locking entirely above the visible rows scrolls the bottom 10 rows away: whatever is unfilled there
        # stays wrong for good.
        if all(y >= E.VISIBLE for _, y in cells):
            for y in range(E.ZEN_CLEAR_ROWS):
                s += w.sealed * sum(1 for x in range(W) if fill[y][x] and not board[y * W + x])
        # Cells that should be filled and are still empty, grouped into pockets (4-connected through such
        # cells). A pocket open to the top of the stack can still take anything; a closed one must be filled
        # by whole pieces, so a size that is not a multiple of 4 leaves cells empty for good.
        stack_top = max((y + 1 for y in range(top) for x in range(W) if board[y * W + x]), default=0)
        empty = {(x, y) for y in range(top) for x in range(W) if fill[y][x] and not board[y * W + x]}
        # Reachability through any empty cells (gaps included) from above the stack.
        air = set()
        st = [(x, top - 1) for x in range(W)]
        while st:
            x, y = st.pop()
            if (x, y) in air or not (0 <= x < W and 0 <= y < top) or board[y * W + x]:
                continue
            air.add((x, y))
            st += [(x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)]
        seen = set()
        for c in empty:
            if c in seen:
                continue
            comp = [c]
            seen.add(c)
            k = 0
            while k < len(comp):
                x, y = comp[k]
                k += 1
                for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if n in empty and n not in seen:
                        seen.add(n)
                        comp.append(n)
            if max(y for _, y in comp) >= stack_top:
                continue  # open to the top: part of the work area
            reachable = [q for q in comp if q in air]
            dead = len(comp) - len(reachable)
            s += w.sealed * dead
            rem = len(reachable) % 4
            s += w.pocket * (len(reachable) if len(reachable) < 4 else rem)
            for x, y in reachable:
                if any(board[yy * W + x] for yy in range(y + 1, min(top, y + 4))):
                    s += w.covered
        heights = []
        for x in range(TEXT_TOP, TEXT_TOP + 5):
            low = next((y for y in range(top) if fill[y][x] and not board[y * W + x]), top)
            heights.append(low)
        s += w.bumpy * sum(abs(a - b) for a, b in zip(heights, heights[1:]))
        return s

    def _frontier_low(self, fill, board) -> int:
        for y, row in enumerate(fill):
            if any(row[x] and not board[y * W + x] for x in range(TEXT_TOP, TEXT_TOP + 5)):
                return y
        return 0

    def choose(self, state: GameState) -> Move:
        """Beam search over the known pieces (current, hold and preview), `depth` pieces deep."""
        layer = []  # (total, first move, state)
        for m in moves(state):
            sc = self.score(state, E.place_cells(state.board, m.piece), m.piece)
            layer.append((sc, m, state, m))
        layer.sort(key=lambda t: t[0])
        layer = layer[: self.beam]
        for _ in range(self.depth - 1):
            nxt_layer = []
            for total, first, st, m in layer:
                after = apply(st, m)
                if after.active is None:
                    nxt_layer.append((total, first, st, m))
                    continue
                opts = []
                for m2 in moves(after):
                    opts.append((total + self.score(after, E.place_cells(after.board, m2.piece), m2.piece), first, after, m2))
                opts.sort(key=lambda t: t[0])
                nxt_layer += opts[: self.beam]
            nxt_layer.sort(key=lambda t: t[0])
            layer = nxt_layer[: self.beam]
        return layer[0][1]


def apply(state: GameState, m: Move) -> GameState:
    s = state
    if m.path.startswith("H"):
        s = E.hold_now(s)
    s = replace(s, active=m.piece, last_was_rotation=False, last_kick=-1)
    return E.lock_and_spawn(s)


class TilingPlanner(Planner):
    """Keeps the cells still to fill tileable. For each move that puts no cell on a letter gap, it counts
    the fewest cells in the next WINDOW rows (above the lowest unfilled cell) that could never be covered
    by tetrominoes afterwards (tiling.py), and takes the move with the fewest, then the lowest."""

    WINDOW = 8
    FLEX_CELLS = 3
    REACH = 5
    SPAWN_ROW = 18  # keep the spawn area clear until the bottom 10 rows are done

    def __init__(self, tape: Tape | None = None, budget: int = 1500, soft_margins: bool = True) -> None:
        super().__init__(tape, beam=1, depth=1)
        self.budget = budget
        # With soft margins only the letter band must be exact; the margins either side take pieces
        # that fit nowhere else, and a hole there is cheap (it sits outside the letters).
        self.optional = (lambda x, y: not TEXT_TOP <= x < TEXT_TOP + 5) if soft_margins else (lambda x, y: False)
        self.fallbacks = 0
        self.lookahead = 4
        self.use_flex = False

    def _want(self, state: GameState):
        off = E.ZEN_CLEAR_ROWS * state.zen_clears
        return lambda x, y: self.tape.fill(y + off)[x]

    def _cost(self, state: GameState, m: Move, best: int) -> int | None:
        want = self._want(state)
        cells = [(m.piece.x + dx, m.piece.y + dy) for dx, dy in P.cells(m.piece.type, m.piece.rot)]
        if any(not want(x, y) for x, y in cells):
            return None
        board = state.board
        dead = self._dead(state)
        bottom_done = all(board[y * W + x] or not want(x, y) or self.optional(x, y) or (x, y) in dead
                          for y in range(E.ZEN_CLEAR_ROWS) for x in range(W))
        if not bottom_done and any(y >= self.SPAWN_ROW and 2 <= x <= 7 for x, y in cells):
            return None
        filled = {(x, y) for y in range(E.HEIGHT) for x in range(W) if board[y * W + x]} | set(cells)
        free = lambda x, y: self.optional(x, y) or (x, y) in dead
        # Cells this move seals off for good count as defects too (the window alone would miss them).
        now_dead = _unreachable(filled, want, self.optional)
        sealed = len(now_dead - dead)
        if sealed > best:
            return sealed
        y0 = next((y for y in range(E.HEIGHT) if any(want(x, y) and (x, y) not in filled and not free(x, y)
                                                     for x in range(W))), 0)
        return sealed + defects(filled, want, y0, y0 + self.WINDOW, most=best - sealed, budget=self.budget,
                                optional=lambda x, y: free(x, y) or (x, y) in now_dead)

    def _flex(self, state: GameState, m: Move, want, dead) -> int:
        """How many piece types could next cover one of the lowest few band cells still to fill: a board
        that many pieces fit keeps working whatever the randomizer deals."""
        filled = {(x, y) for y in range(E.HEIGHT) for x in range(W) if state.board[y * W + x]}
        filled |= {(m.piece.x + dx, m.piece.y + dy) for dx, dy in P.cells(m.piece.type, m.piece.rot)}
        todo = [(x, y) for y in range(E.HEIGHT) for x in range(TEXT_TOP, TEXT_TOP + 5)
                if want(x, y) and (x, y) not in filled and (x, y) not in dead][: self.FLEX_CELLS]
        colmax = [max((y for (cx, y) in filled if cx == x), default=-1) for x in range(W)]
        types = set()
        for cx, cy in todo:
            for t, shape in SHAPE_TYPES:
                if t in types:
                    continue
                for ax, ay in shape:  # any of the shape's cells may sit on the target cell
                    cells = [(cx + dx - ax, cy + dy - ay) for dx, dy in shape]
                    if not all(0 <= x < W and y >= 0 and want(x, y) and (x, y) not in filled for x, y in cells):
                        continue
                    if not any(y == 0 or (x, y - 1) in filled for x, y in cells):
                        continue
                    if not all(y > colmax[x] for x, y in cells):
                        continue
                    types.add(t)
                    break
        return len(types)

    def _dead(self, state: GameState) -> set:
        """Empty cells no piece can reach any more: not connected to the open area above the stack."""
        key = (state.board, state.zen_clears)
        if getattr(self, "_dead_key", None) == key:
            return self._dead_val
        board = state.board
        dead = _unreachable({(x, y) for y in range(E.HEIGHT) for x in range(W) if board[y * W + x]},
                            self._want(state), self.optional)
        self._dead_key, self._dead_val = key, dead
        return dead

    def ranked(self, state: GameState, limit: int = 3) -> list[tuple[tuple, Move]]:
        """Moves that put no cell on a gap, best first: fewest defects, then the most cells in the letter
        band (the margins only take what the band cannot), then the lowest."""
        out = []
        want = self._want(state)
        dead = self._dead(state)
        board = state.board
        y0 = next((y for y in range(E.HEIGHT) if any(want(x, y) and not board[y * W + x] and not self.optional(x, y)
                                                     and (x, y) not in dead for x in range(W))), 0)
        for m in moves(state):
            c = self._cost(state, m, limit)
            if c is None:
                continue
            cells = [(m.piece.x + dx, m.piece.y + dy) for dx, dy in P.cells(m.piece.type, m.piece.rot)]
            band = sum(1 for x, _ in cells if not self.optional(x, 0))
            ys = [y for _, y in cells]
            flex = self._flex(state, m, want, dead) if c == 0 and self.use_flex else 0
            out.append(((c, -flex, -min(band, 1), max(ys), sum(ys)), m))
        out.sort(key=lambda t: t[0])
        return out

    def choose(self, state: GameState) -> Move:
        ranked = self.ranked(state)
        if not ranked:
            self.fallbacks += 1
            return super().choose(state)
        # Look one piece ahead: among the best few, prefer one that leaves the next piece a clean move.
        best = ranked[0]
        for key, m in ranked[:self.lookahead]:
            after = apply(state, m)
            if after.active is None:
                return m
            nxt = self.ranked(after, limit=key[0])
            if nxt and nxt[0][0][0] <= key[0]:
                return m
        return best[1]


SHAPE_TYPES = [(t, P.cells(t, r)) for t in P.PieceType for r in range(4)]

_SEALED_CACHE: dict = {}


def _sealed(filled) -> set:
    """Empty cells not connected to the open area above the stack (through empty cells)."""
    key = frozenset(filled)
    hit = _SEALED_CACHE.get(key)
    if hit is not None:
        return hit
    top = E.VISIBLE + 4
    air = set()
    st = [(x, top - 1) for x in range(W)]
    while st:
        x, y = st.pop()
        if (x, y) in air or not (0 <= x < W and 0 <= y < top) or (x, y) in filled:
            continue
        air.add((x, y))
        st += [(x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)]
    out = {(x, y) for y in range(top) for x in range(W) if (x, y) not in filled and (x, y) not in air}
    if len(_SEALED_CACHE) > 4096:
        _SEALED_CACHE.clear()
    _SEALED_CACHE[key] = out
    return out


def _unreachable(filled, want, optional) -> set:
    """Band cells still to fill that no tetromino can reach any more: every placement covering them
    either overlaps something or cannot get there by a drop and a short tuck (as in tiling.py)."""
    top = E.VISIBLE + 4
    colmax = [max((y for (cx, y) in filled if cx == x), default=-1) for x in range(W)]
    out = set()
    for y in range(top):
        for x in range(W):
            if (x, y) in filled or not want(x, y) or optional(x, y):
                continue
            if y > colmax[x]:
                continue  # open above
            if not _coverable(x, y, filled, want, colmax):
                out.add((x, y))
    return out


def _coverable(cx: int, cy: int, filled, want, colmax) -> bool:
    for _, shape in SHAPE_TYPES:
        for ax, ay in shape:
            cells = [(cx + dx - ax, cy + dy - ay) for dx, dy in shape]
            if not all(0 <= x < W and y >= 0 and (x, y) not in filled and want(x, y) for x, y in cells):
                continue
            for d in TUCKS:
                if not all(0 <= x + d < W and y > colmax[x + d] for x, y in cells):
                    continue
                step = 1 if d > 0 else -1
                if all(all((x + k, y) not in filled for x, y in cells) for k in range(d, 0, -step)):
                    return True
    return False


def _height_key(p: ActivePiece):
    ys = [p.y + dy for _, dy in P.cells(p.type, p.rot)]
    return (max(ys), sum(ys))
