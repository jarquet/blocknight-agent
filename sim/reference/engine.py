"""Deterministic 60 Hz engine: a line-by-line port of Block Night's `core/rules/Engine.kt`.

This is the project's source of truth for game logic (see docs/rules-spec.md). It favours
readability and exact parity over speed. States are immutable; every function returns a new
state. Only the free-play modes (Zen, Marathon, Sprint, Ultra) are modelled. Campaign-only
features (special cells, objectives other than lines, piece budgets, rising garbage) are
left out.

Board layout: a flat tuple of 400 ints, index = y * 10 + x, y = 0 is the bottom row.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, IntEnum

from . import pieces as P
from .pieces import PieceType
from .rng import piece_at

WIDTH = 10
HEIGHT = 40
VISIBLE = 20
EMPTY = 0

LOCK_DELAY_TICKS = 30
MAX_LOCK_RESETS = 15
ARE_TICKS = 6
LINE_CLEAR_DELAY_TICKS = 15
SOFT_DROP_MULTIPLIER = 20
ULTRA_TICKS = 7200
ZEN_CLEAR_ROWS = 10
ONE_ROW = 65536

# core/rules/GravityTable.kt: rows x 65536 per tick, for levels 1..15.
GRAVITY_PER_TICK = (0, 1092, 1377, 1768, 2311, 3075, 4169, 5759, 8107,
                    11634, 17026, 25416, 38709, 60169, 95483, 154742)

LINE_POINTS = (0, 100, 300, 500, 800)
SPIN_FULL_POINTS = (400, 800, 1200, 1600)
SPIN_MINI_POINTS = (100, 200, 400)
PERFECT_POINTS = (800, 1200, 1800, 2000)


class Mode(Enum):
    CAMPAIGN = 0
    MARATHON = 1
    SPRINT = 2
    ULTRA = 3
    ZEN = 4


class Command(IntEnum):
    SHIFT_LEFT = 0
    SHIFT_RIGHT = 1
    ROTATE_CW = 2
    ROTATE_CCW = 3
    SOFT_DROP_START = 4
    SOFT_DROP_STOP = 5
    HARD_DROP = 6
    HOLD = 7
    SONIC_DROP = 8


class SpinKind(IntEnum):
    NONE = 0
    MINI = 1
    FULL = 2


class LossReason(IntEnum):
    BLOCK_OUT = 0
    LOCK_OUT = 1
    GARBAGE_OVERFLOW = 2
    OUT_OF_PIECES = 3


# Outcome codes: None = still playing.
OUTCOME_WON = "won"
OUTCOME_TIME_UP = "time_up"


def outcome_lost(reason: LossReason) -> tuple[str, LossReason]:
    return ("lost", reason)


@dataclass(frozen=True)
class Rules:
    mode: Mode
    speed_level: int
    preview_count: int = 3
    allow_hold: bool = True
    seed: int = 0
    opening: tuple[PieceType, ...] = ()
    initial_board: tuple[int, ...] = (EMPTY,) * (WIDTH * HEIGHT)
    objective_lines: int | None = None  # Sprint: Lines(40)

    def __post_init__(self) -> None:
        if not 1 <= self.speed_level <= 15:
            raise ValueError(f"speed_level {self.speed_level} outside 1..15")
        if len(self.initial_board) != WIDTH * HEIGHT:
            raise ValueError("initial_board needs 400 cells")


@dataclass(frozen=True)
class ActivePiece:
    type: PieceType
    rot: int
    x: int
    y: int


@dataclass(frozen=True)
class GameState:
    rules: Rules
    board: tuple[int, ...]
    active: ActivePiece | None
    are: int = 0
    next_index: int = 0
    hold: PieceType | None = None
    hold_used: bool = False
    lock_timer: int = 0
    resets: int = 0
    lowest_y: int = 2**31 - 1
    gravity_acc: int = 0
    soft_drop: bool = False
    last_was_rotation: bool = False
    last_kick: int = -1
    buffered_rotation: int = 0
    buffered_hold: bool = False
    combo: int = -1
    streak: int = 0
    back_to_back: bool = False
    score: int = 0
    lines: int = 0
    pieces: int = 0
    quads: int = 0
    tspins: int = 0
    perfect_clears: int = 0
    max_streak: int = 0
    zen_clears: int = 0
    ticks: int = 0
    outcome: object = None
    queue: tuple[PieceType, ...] | None = None  # writable queue (Adversary mode); None = the seeded bag

    @property
    def is_finished(self) -> bool:
        return self.outcome is not None

    @property
    def level(self) -> int:
        if self.rules.mode is Mode.MARATHON:
            return min(15, self.rules.speed_level + self.lines // 10)
        return self.rules.speed_level

    def preview(self) -> list[PieceType]:
        if self.queue is not None:
            return list(self.queue[self.next_index:self.next_index + 1])
        return [piece_at(self.rules.seed, self.rules.opening, self.next_index + i)
                for i in range(self.rules.preview_count)]

    def piece_at(self, index: int) -> PieceType:
        """The piece at a queue position. A writable queue must have been filled up to there."""
        if self.queue is not None:
            return self.queue[index]
        return piece_at(self.rules.seed, self.rules.opening, index)


# ---------------------------------------------------------------------------- board helpers

def board_get(board: tuple[int, ...], x: int, y: int) -> int:
    return board[y * WIDTH + x]


def can_place(board: tuple[int, ...], piece: PieceType, rot: int, x: int, y: int) -> bool:
    for dx, dy in P.cells(piece, rot):
        cx, cy = x + dx, y + dy
        if cx < 0 or cx >= WIDTH or cy < 0 or cy >= HEIGHT:
            return False
        if board[cy * WIDTH + cx] != EMPTY:
            return False
    return True


def can_place_piece(board: tuple[int, ...], p: ActivePiece) -> bool:
    return can_place(board, p.type, p.rot, p.x, p.y)


def is_grounded(board: tuple[int, ...], p: ActivePiece) -> bool:
    return not can_place(board, p.type, p.rot, p.x, p.y - 1)


def try_rotate(board: tuple[int, ...], p: ActivePiece, direction: int) -> tuple[ActivePiece, int] | None:
    if p.type is PieceType.O:
        return None
    to = (p.rot + direction) & 3
    for index, (kx, ky) in enumerate(P.kicks(p.type, p.rot, to)):
        cand = ActivePiece(p.type, to, p.x + kx, p.y + ky)
        if can_place_piece(board, cand):
            return cand, index
    return None


def try_shift(board: tuple[int, ...], p: ActivePiece, dx: int) -> ActivePiece | None:
    moved = replace(p, x=p.x + dx)
    return moved if can_place_piece(board, moved) else None


def place_cells(board: tuple[int, ...], p: ActivePiece) -> tuple[int, ...]:
    arr = list(board)
    for dx, dy in P.cells(p.type, p.rot):
        arr[(p.y + dy) * WIDTH + (p.x + dx)] = int(p.type)
    return tuple(arr)


def is_row_full(board: tuple[int, ...], y: int) -> bool:
    row = board[y * WIDTH:(y + 1) * WIDTH]
    return EMPTY not in row


def remove_rows(board: tuple[int, ...], rows: list[int]) -> tuple[int, ...]:
    removed = set(rows)
    keep = [board[y * WIDTH:(y + 1) * WIDTH] for y in range(HEIGHT) if y not in removed]
    out: list[int] = []
    for row in keep:
        out.extend(row)
    out.extend([EMPTY] * (WIDTH * HEIGHT - len(out)))
    return tuple(out)


def board_is_empty(board: tuple[int, ...]) -> bool:
    return not any(board)


def drop_distance(board: tuple[int, ...], p: ActivePiece) -> int:
    rows = 0
    while can_place(board, p.type, p.rot, p.x, p.y - rows - 1):
        rows += 1
    return rows


# ---------------------------------------------------------------------------- game flow

def new_game(rules: Rules) -> GameState:
    state = GameState(rules=rules, board=rules.initial_board, active=None)
    return _spawn(state)


def step(state: GameState, commands: list[Command] | tuple[Command, ...] = ()) -> GameState:
    """Advance one 60 Hz tick with the commands queued for it (Engine.step)."""
    if state.is_finished:
        return state
    s = replace(state, ticks=state.ticks + 1)
    if s.active is None:
        s = _handle_are(s, commands)
    else:
        s = _handle_falling(s, commands)
    if s.outcome is None and s.rules.mode is Mode.ULTRA and s.ticks >= ULTRA_TICKS:
        s = replace(s, outcome=OUTCOME_TIME_UP)
    return s


def _handle_are(state: GameState, commands) -> GameState:
    s = state
    for c in commands:
        if c is Command.ROTATE_CW:
            s = replace(s, buffered_rotation=s.buffered_rotation + 1)
        elif c is Command.ROTATE_CCW:
            s = replace(s, buffered_rotation=s.buffered_rotation - 1)
        elif c is Command.HOLD:
            if s.rules.allow_hold:
                s = replace(s, buffered_hold=True)
        elif c is Command.SOFT_DROP_START:
            s = replace(s, soft_drop=True)
        elif c is Command.SOFT_DROP_STOP:
            s = replace(s, soft_drop=False)
    if s.are > 0:
        s = replace(s, are=s.are - 1)
    if s.are == 0:
        s = _spawn(s)
    return s


def _handle_falling(state: GameState, commands) -> GameState:
    s = state
    for c in commands:
        p = s.active
        if p is None:
            break
        if c is Command.SHIFT_LEFT:
            s = _move_shift(s, -1)
        elif c is Command.SHIFT_RIGHT:
            s = _move_shift(s, 1)
        elif c is Command.ROTATE_CW:
            s = _rotate(s, 1)
        elif c is Command.ROTATE_CCW:
            s = _rotate(s, -1)
        elif c is Command.SOFT_DROP_START:
            s = replace(s, soft_drop=True)
        elif c is Command.SOFT_DROP_STOP:
            s = replace(s, soft_drop=False)
        elif c is Command.SONIC_DROP:
            s = _drop_to_floor(s, score_per_row=1)
        elif c is Command.HARD_DROP:
            s = _drop_to_floor(s, score_per_row=2)
            return _lock_piece(s)
        elif c is Command.HOLD:
            if s.rules.allow_hold and not s.hold_used:
                s = _hold_piece(replace(s, active=None), p)
                if s.outcome is not None:
                    return s
        if s.outcome is not None:
            return s

    s = _apply_gravity(s)
    active = s.active
    if active is None:
        return s
    if is_grounded(s.board, active):
        s = replace(s, lock_timer=s.lock_timer + 1)
        if s.lock_timer >= LOCK_DELAY_TICKS or s.resets >= MAX_LOCK_RESETS:
            return _lock_piece(s)
    else:
        s = replace(s, lock_timer=0)
    return s


def _apply_gravity(state: GameState) -> GameState:
    s = state
    p = s.active
    if p is None:
        return s
    multiplier = SOFT_DROP_MULTIPLIER if s.soft_drop else 1
    acc = s.gravity_acc + GRAVITY_PER_TICK[s.level] * multiplier
    while acc >= ONE_ROW:
        lower = replace(p, y=p.y - 1)
        if can_place_piece(s.board, lower):
            p = lower
            acc -= ONE_ROW
            s = replace(s, last_was_rotation=False)
            if s.soft_drop:
                s = replace(s, score=s.score + 1)
        else:
            acc = ONE_ROW
            break
    s = replace(s, gravity_acc=acc, active=p)
    if p.y < s.lowest_y:
        s = replace(s, lowest_y=p.y, resets=0, lock_timer=0)
    return s


def _move_shift(state: GameState, dx: int) -> GameState:
    p = state.active
    moved = replace(p, x=p.x + dx)
    if not can_place_piece(state.board, moved):
        return state
    return _after_move(replace(state, active=moved, last_was_rotation=False))


def _rotate(state: GameState, direction: int) -> GameState:
    result = try_rotate(state.board, state.active, direction)
    if result is None:
        return state
    moved, kick = result
    return _after_move(replace(state, active=moved, last_was_rotation=True, last_kick=kick))


def _after_move(state: GameState) -> GameState:
    p = state.active
    if not is_grounded(state.board, p):
        return state
    return replace(state, lock_timer=0, resets=state.resets + 1)


def _drop_to_floor(state: GameState, score_per_row: int) -> GameState:
    p = state.active
    rows = drop_distance(state.board, p)
    if rows == 0:
        return state
    p = replace(p, y=p.y - rows)
    s = replace(state, active=p, last_was_rotation=False, last_kick=-1,
                score=state.score + rows * score_per_row, lock_timer=0, gravity_acc=0)
    if p.y < s.lowest_y:
        s = replace(s, lowest_y=p.y, resets=0)
    return s


def _spawn(state: GameState) -> GameState:
    s = state
    attempts = 0
    while True:
        t = s.piece_at(s.next_index)
        s = replace(s, next_index=s.next_index + 1)
        base = ActivePiece(t, 0, P.spawn_x(t), P.spawn_y(t))
        if can_place_piece(s.board, base):
            return _place_new_piece(s, base)
        attempts += 1
        if s.rules.mode is Mode.ZEN and attempts <= 4:
            s = _clear_bottom_rows_for_zen(s)
            s = replace(s, next_index=s.next_index - 1)
            continue
        return _end(replace(s, active=None), outcome_lost(LossReason.BLOCK_OUT))


def _place_new_piece(state: GameState, base: ActivePiece) -> GameState:
    p = base
    rotated = False
    net = state.buffered_rotation
    if net != 0 and p.type is not PieceType.O:
        direction = 1 if net > 0 else -1
        for _ in range(abs(net) % 4):
            nxt = try_rotate(state.board, p, direction)
            if nxt is not None:
                p = nxt[0]
                rotated = True
    lower = replace(p, y=p.y - 1)
    dropped = can_place_piece(state.board, lower)
    if dropped:
        p = lower
    s = replace(state, active=p, are=0, lock_timer=0, resets=0, lowest_y=p.y, gravity_acc=0,
                last_was_rotation=rotated and not dropped, last_kick=-1, buffered_rotation=0)
    if state.buffered_hold:
        s = replace(s, buffered_hold=False)
        if s.rules.allow_hold and not s.hold_used:
            s = _hold_piece(replace(s, active=None), p)
    return s


def _hold_piece(state: GameState, current: ActivePiece) -> GameState:
    previous = state.hold
    s0 = replace(state, hold=current.type, hold_used=True)
    if previous is None:
        return _spawn(replace(s0, active=None))
    base = ActivePiece(previous, 0, P.spawn_x(previous), P.spawn_y(previous))
    if not can_place_piece(s0.board, base):
        return _end(replace(s0, active=None), outcome_lost(LossReason.BLOCK_OUT))
    return _place_new_piece(s0, base)


def _lock_piece(state: GameState) -> GameState:
    piece = state.active
    if piece is None:
        return state
    level = state.level
    mode = state.rules.mode
    spin = detect_spin(state.board, piece, state.last_was_rotation, state.last_kick)
    board = place_cells(state.board, piece)

    top_reached = all(piece.y + dy >= VISIBLE for _, dy in P.cells(piece.type, piece.rot))
    clear_rows = [y for y in range(HEIGHT) if is_row_full(board, y)]
    n = len(clear_rows)
    if n > 0:
        board = remove_rows(board, clear_rows)

    was_b2b = state.back_to_back
    difficult = n == 4 or (spin is not SpinKind.NONE and n > 0)
    points = 0
    if spin is not SpinKind.NONE or n > 0:
        points = _action_points(spin, n, level)
    if difficult and was_b2b and points > 0:
        points = points * 3 // 2
    new_combo = state.combo + 1 if n > 0 else -1
    new_streak = state.streak + 1 if n > 0 else 0
    if n > 0 and new_combo >= 1:
        points += 50 * new_combo * level
    if n == 0:
        new_b2b = was_b2b
    elif difficult:
        new_b2b = True
    else:
        new_b2b = False
    perfect = n > 0 and board_is_empty(board)
    if perfect:
        points += PERFECT_POINTS[min(max(n - 1, 0), 3)] * level + (3200 if n == 4 and was_b2b else 0)

    s = replace(
        state,
        board=board,
        active=None,
        are=ARE_TICKS + (LINE_CLEAR_DELAY_TICKS if n > 0 else 0),
        lock_timer=0,
        resets=0,
        gravity_acc=0,
        last_was_rotation=False,
        last_kick=-1,
        hold_used=False,
        combo=new_combo,
        streak=new_streak,
        max_streak=max(state.max_streak, new_streak),
        back_to_back=new_b2b,
        score=state.score + points,
        lines=state.lines + n,
        pieces=state.pieces + 1,
        quads=state.quads + (1 if n == 4 else 0),
        tspins=state.tspins + (1 if spin is SpinKind.FULL and n > 0 else 0),
        perfect_clears=state.perfect_clears + (1 if perfect else 0),
    )
    if top_reached and mode is Mode.ZEN:
        s = _clear_bottom_rows_for_zen(s)
    if s.rules.objective_lines is not None and s.lines >= s.rules.objective_lines:
        return _end(s, OUTCOME_WON)
    if mode is Mode.ZEN:
        return s
    if top_reached:
        return _end(s, outcome_lost(LossReason.LOCK_OUT))
    return s


def _end(state: GameState, outcome) -> GameState:
    return replace(state, outcome=outcome, active=None, are=0)


def _action_points(spin: SpinKind, n: int, level: int) -> int:
    if spin is SpinKind.NONE:
        base = LINE_POINTS[min(max(n, 0), 4)]
    elif spin is SpinKind.FULL:
        base = 800 if n >= 4 else SPIN_FULL_POINTS[min(max(n, 0), 3)]
    else:
        base = SPIN_MINI_POINTS[min(max(n, 0), 2)]
    return base * level


def detect_spin(board: tuple[int, ...], piece: ActivePiece, last_was_rotation: bool, last_kick: int) -> SpinKind:
    if piece.type is not PieceType.T or not last_was_rotation:
        return SpinKind.NONE
    cx, cy = piece.x + 1, piece.y + 1

    def occupied(x: int, y: int) -> bool:
        return x < 0 or x >= WIDTH or y < 0 or (y < HEIGHT and board[y * WIDTH + x] != EMPTY)

    corners = [(cx - 1, cy - 1), (cx + 1, cy - 1), (cx - 1, cy + 1), (cx + 1, cy + 1)]
    if sum(occupied(x, y) for x, y in corners) < 3:
        return SpinKind.NONE
    rot = piece.rot & 3
    if rot == 0:
        front = [(cx - 1, cy + 1), (cx + 1, cy + 1)]
    elif rot == 1:
        front = [(cx + 1, cy - 1), (cx + 1, cy + 1)]
    elif rot == 2:
        front = [(cx - 1, cy - 1), (cx + 1, cy - 1)]
    else:
        front = [(cx - 1, cy - 1), (cx - 1, cy + 1)]
    if sum(occupied(x, y) for x, y in front) == 2:
        return SpinKind.FULL
    if last_kick == 4:
        return SpinKind.FULL
    return SpinKind.MINI


def _clear_bottom_rows_for_zen(state: GameState) -> GameState:
    return replace(state, board=remove_rows(state.board, list(range(ZEN_CLEAR_ROWS))),
                   zen_clears=state.zen_clears + 1)


# ---------------------------------------------------------------------------- step mode (no gravity)

def lock_and_spawn(state: GameState) -> GameState:
    """Lock the active piece and spawn the next one immediately, without ARE (Engine.lockAndSpawn)."""
    locked = _lock_piece(state)
    if locked.outcome is not None:
        return locked
    return _spawn(locked)


def hold_now(state: GameState) -> GameState | None:
    piece = state.active
    if piece is None or not state.rules.allow_hold or state.hold_used:
        return None
    return _hold_piece(replace(state, active=None), piece)


def shift_step(state: GameState, dx: int) -> GameState | None:
    moved = try_shift(state.board, state.active, dx)
    if moved is None:
        return None
    return replace(state, active=moved, last_was_rotation=False, last_kick=-1)


def rotate_step(state: GameState, direction: int) -> GameState | None:
    result = try_rotate(state.board, state.active, direction)
    if result is None:
        return None
    moved, kick = result
    return replace(state, active=moved, last_was_rotation=True, last_kick=kick)


def down_step(state: GameState) -> GameState | None:
    p = state.active
    moved = replace(p, y=p.y - 1)
    if not can_place_piece(state.board, moved):
        return None
    return replace(state, active=moved, last_was_rotation=False, last_kick=-1)


# ---------------------------------------------------------------------------- writable queue (Adversary mode)

def start_dealt(state: GameState) -> GameState:
    """Switch a new game to a writable queue. Active and Next come from the seeded bag, uncounted. The
    third entry is the filler a first hold would use up (see `deal`)."""
    r = state.rules
    return replace(state, queue=tuple(piece_at(r.seed, r.opening, i) for i in range(3)))


def deal(state: GameState, shape: PieceType) -> GameState:
    """Put `shape` in Next. While the hold slot is empty, a hold would use up two entries, so the one
    after Next is filled as well, from the seeded bag. That filler is replaced by the next deal unless the
    Player does make its first hold; it is never counted by the penalty rule."""
    r, i = state.rules, state.next_index
    queue = state.queue[:i] + (shape,)
    if state.hold is None:
        queue += (piece_at(r.seed, r.opening, i + 1),)
    return replace(state, queue=queue)


# ---------------------------------------------------------------------------- hashing (parity tests)

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
_MASK64 = (1 << 64) - 1


def outcome_code(outcome) -> int:
    if outcome is None:
        return 0
    if outcome == OUTCOME_WON:
        return 1
    if outcome == OUTCOME_TIME_UP:
        return 2
    return 10 + int(outcome[1])


def full_state_values(s: GameState) -> list[int]:
    """Every rule-relevant field, in a fixed order shared with the Kotlin oracle."""
    a = s.active
    vals = list(s.board)
    vals += [int(a.type), a.rot, a.x, a.y] if a is not None else [0, 0, 0, 0]
    vals += [s.are, s.next_index, int(s.hold) if s.hold is not None else 0, int(s.hold_used),
             s.lock_timer, s.resets, s.lowest_y, s.gravity_acc, int(s.soft_drop),
             int(s.last_was_rotation), s.last_kick, s.buffered_rotation, int(s.buffered_hold),
             s.combo, s.streak, int(s.back_to_back), s.score, s.lines, s.pieces, s.quads,
             s.tspins, s.perfect_clears, s.max_streak, s.zen_clears, s.ticks, outcome_code(s.outcome)]
    return vals


def full_state_hash(s: GameState) -> str:
    """FNV-1a over `full_state_values`, as the Kotlin oracle computes it (signed Long semantics)."""
    h = FNV_OFFSET
    for v in full_state_values(s):
        h = ((h ^ (v & _MASK64)) * FNV_PRIME) & _MASK64
    return f"{h:016x}"
