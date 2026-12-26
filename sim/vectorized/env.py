"""Batched step-mode Block Night sim on torch tensors.

Implements the same step-mode rules as sim/reference (Engine.lockAndSpawn, holdNow, and the
hard-drop placement set from `placements.hard_drop_placements`) for N games at once, on CPU or
GPU. There is no per-tick timing here: the agent acts once per piece (ADR 0002).

Action space: A = 2 (hold) x 4 (rotation sequence "", "c", "cc", "w") x 11 (final x, -2..8) = 88
slots. Slot order matches the order of `hard_drop_placements`, so the i-th valid slot is the
reference's i-th placement. Invalid or duplicate slots are masked.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch

from sim.reference import engine as E

from . import rng
from .tables import on

W, H, VISIBLE = E.WIDTH, E.HEIGHT, E.VISIBLE
O_PIECE, T_PIECE = 2, 3
ZEN, MARATHON = E.Mode.ZEN.value, E.Mode.MARATHON.value
OUTCOME_WON, LOST_BLOCK_OUT, LOST_LOCK_OUT = 1, 10 + E.LossReason.BLOCK_OUT, 10 + E.LossReason.LOCK_OUT
ROTATION_SEQUENCES = ("", "c", "cc", "w")
XS = range(-2, 9)
NX = len(XS)
A = 2 * len(ROTATION_SEQUENCES) * NX  # 88
MAX_OPENING = 14


@dataclass(frozen=True)
class Batch:
    board: torch.Tensor        # (N, 40, 10) int8 cell codes
    piece: torch.Tensor        # active piece code, 0 = none
    rot: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    last_rot: torch.Tensor     # bool
    last_kick: torch.Tensor
    hold: torch.Tensor         # 0 = empty
    hold_used: torch.Tensor    # bool
    next_index: torch.Tensor
    combo: torch.Tensor
    streak: torch.Tensor
    max_streak: torch.Tensor
    b2b: torch.Tensor          # bool
    score: torch.Tensor
    lines: torch.Tensor
    pieces: torch.Tensor
    quads: torch.Tensor
    tspins: torch.Tensor
    perfect_clears: torch.Tensor
    zen_clears: torch.Tensor
    outcome: torch.Tensor      # 0 playing, 1 won, 2 time up, 10 + LossReason
    # Rules, per game.
    mode: torch.Tensor
    speed: torch.Tensor
    allow_hold: torch.Tensor   # bool
    seed: torch.Tensor
    opening: torch.Tensor      # (N, 14) piece codes
    opening_len: torch.Tensor
    objective_lines: torch.Tensor  # 0 = none
    dealt: torch.Tensor        # bool: writable queue (Adversary mode), kept in `opening` as a ring

    @property
    def n(self) -> int:
        return self.piece.shape[0]

    @property
    def device(self) -> torch.device:
        return self.piece.device

    def map(self, fn) -> "Batch":
        return Batch(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def take(self, index: torch.Tensor) -> "Batch":
        return self.map(lambda t: t[index])


def where(mask: torch.Tensor, a: Batch, b: Batch) -> Batch:
    """Per-game select: a where mask else b."""
    out = {}
    for f in fields(a):
        ta, tb = getattr(a, f.name), getattr(b, f.name)
        m = mask.view(-1, *([1] * (ta.dim() - 1)))
        out[f.name] = torch.where(m, ta, tb)
    return Batch(**out)


# ---------------------------------------------------------------------------- construction

def reset(rules: list[E.Rules], device: torch.device | str = "cpu") -> Batch:
    """New games (Engine.newGame) for the given rules."""
    device = torch.device(device)
    n = len(rules)
    i64 = dict(dtype=torch.int64, device=device)
    zeros = torch.zeros(n, **i64)
    opening = torch.zeros(n, MAX_OPENING, **i64)
    for i, r in enumerate(rules):
        for j, t in enumerate(r.opening):
            opening[i, j] = int(t)
    b = Batch(
        board=torch.tensor([r.initial_board for r in rules], dtype=torch.int8, device=device).view(n, H, W),
        piece=zeros, rot=zeros, x=zeros, y=zeros,
        last_rot=torch.zeros(n, dtype=torch.bool, device=device), last_kick=zeros - 1,
        hold=zeros, hold_used=torch.zeros(n, dtype=torch.bool, device=device), next_index=zeros,
        combo=zeros - 1, streak=zeros, max_streak=zeros, b2b=torch.zeros(n, dtype=torch.bool, device=device),
        score=zeros, lines=zeros, pieces=zeros, quads=zeros, tspins=zeros, perfect_clears=zeros,
        zen_clears=zeros, outcome=zeros,
        mode=torch.tensor([r.mode.value for r in rules], **i64),
        speed=torch.tensor([r.speed_level for r in rules], **i64),
        allow_hold=torch.tensor([r.allow_hold for r in rules], dtype=torch.bool, device=device),
        seed=torch.tensor([r.seed for r in rules], **i64),
        opening=opening,
        opening_len=torch.tensor([len(r.opening) for r in rules], **i64),
        objective_lines=torch.tensor([r.objective_lines or 0 for r in rules], **i64),
        dealt=torch.zeros(n, dtype=torch.bool, device=device),
    )
    return spawn(b, torch.ones(n, dtype=torch.bool, device=device))


def reset_rows(b: Batch, mask: torch.Tensor, seeds: torch.Tensor) -> Batch:
    """Start new games, with the same rules and an empty board, in the rows where mask is set.
    `seeds` (N,) gives the new seeds (used only where mask). No host round trip."""
    m = mask
    z = lambda t, v: torch.where(m.view(-1, *([1] * (t.dim() - 1))), torch.full_like(t, v), t)  # noqa: E731
    b = replace(
        b, board=z(b.board, 0), piece=z(b.piece, 0), rot=z(b.rot, 0), x=z(b.x, 0), y=z(b.y, 0),
        last_rot=z(b.last_rot, False), last_kick=z(b.last_kick, -1), hold=z(b.hold, 0),
        hold_used=z(b.hold_used, False), next_index=z(b.next_index, 0), combo=z(b.combo, -1),
        streak=z(b.streak, 0), max_streak=z(b.max_streak, 0), b2b=z(b.b2b, False), score=z(b.score, 0),
        lines=z(b.lines, 0), pieces=z(b.pieces, 0), quads=z(b.quads, 0), tspins=z(b.tspins, 0),
        perfect_clears=z(b.perfect_clears, 0), zen_clears=z(b.zen_clears, 0), outcome=z(b.outcome, 0),
        seed=torch.where(m, seeds, b.seed), opening_len=z(b.opening_len, 0),
    )
    fill = m & b.dealt
    if bool(fill.any()):
        b = _fill_opening(b, fill)
    return spawn(b, m)


# ---------------------------------------------------------------------------- writable queue (Adversary mode)

def _fill_opening(b: Batch, mask: torch.Tensor) -> Batch:
    """The first three queue entries of a dealt game: active, Next and the first-hold filler, from the bag."""
    first = torch.cat([rng.bag_permutation(b.seed, torch.zeros_like(b.seed))[:, :3], b.opening[:, 3:]], 1)
    return replace(b, opening=torch.where(mask.unsqueeze(1), first, b.opening))


def start_dealt(b: Batch, mask: torch.Tensor | None = None) -> Batch:
    """Switch new games (empty `Rules.opening`) to a writable queue (sim.reference.engine.start_dealt).
    Restarts through `reset_rows` keep the writable queue."""
    mask = torch.ones(b.n, dtype=torch.bool, device=b.device) if mask is None else mask
    return replace(_fill_opening(b, mask), dealt=b.dealt | mask)


def deal(b: Batch, piece: torch.Tensor, mask: torch.Tensor) -> Batch:
    """Put piece codes (N,) in Next where mask is set, plus the first-hold filler while hold is empty
    (sim.reference.engine.deal)."""
    i = b.next_index
    opening = b.opening.scatter(1, (i % MAX_OPENING).unsqueeze(1), piece.unsqueeze(1))
    empty = mask & (b.hold == 0)
    if bool(empty.any()):
        filler = rng.piece_at(b.seed, b.opening, torch.zeros_like(i), i + 1)
        filled = opening.scatter(1, ((i + 1) % MAX_OPENING).unsqueeze(1), filler.unsqueeze(1))
        opening = torch.where(empty.unsqueeze(1), filled, opening)
    return replace(b, opening=torch.where(mask.unsqueeze(1), opening, b.opening))


def queue_at(b: Batch, index: torch.Tensor) -> torch.Tensor:
    """Piece code at queue position `index` (N,): the writable ring for dealt games, else opening + bag."""
    if not bool(b.dealt.any()):
        return rng.piece_at(b.seed, b.opening, b.opening_len, index)
    ring = b.opening.gather(1, (index % MAX_OPENING).unsqueeze(1)).squeeze(1)
    if bool(b.dealt.all()):
        return ring
    return torch.where(b.dealt, ring, rng.piece_at(b.seed, b.opening, b.opening_len, index))


# ---------------------------------------------------------------------------- geometry

def _cells(piece, rot, x, y):
    c = on("CELLS", piece.device)[piece, rot & 3]  # (..., 4, 2)
    return x.unsqueeze(-1) + c[..., 0], y.unsqueeze(-1) + c[..., 1]


def can_place(board: torch.Tensor, piece, rot, x, y) -> torch.Tensor:
    """board (N, H, W); piece/rot/x/y (N, K) or (N,) -> bool of the same shape."""
    cx, cy = _cells(piece, rot, x, y)
    inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    flat = board.view(board.shape[0], H * W)
    idx = (cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)).view(board.shape[0], -1)
    occupied = flat.gather(1, idx).view(cx.shape) != 0
    return (inside & ~occupied).all(-1)


def try_rotate(board, piece, rot, x, y, direction: int):
    """SRS rotation with kicks. Returns (rot, x, y, kick, ok); unchanged where not ok."""
    d = 0 if direction == 1 else 1
    to = (rot + direction) & 3
    kicks = on("KICKS", board.device)[piece, rot & 3, d]  # (N, 5, 2)
    cx, cy = x.unsqueeze(-1) + kicks[..., 0], y.unsqueeze(-1) + kicks[..., 1]  # (N, 5)
    k5 = lambda t: t.unsqueeze(-1).expand_as(cx)  # noqa: E731
    fits = can_place(board, k5(piece), k5(to), cx, cy) & k5(piece != O_PIECE)
    ok = fits.any(-1)
    kick = fits.to(torch.int8).argmax(-1)  # first fitting kick
    nx = cx.gather(-1, kick.unsqueeze(-1)).squeeze(-1)
    ny = cy.gather(-1, kick.unsqueeze(-1)).squeeze(-1)
    return (torch.where(ok, to, rot), torch.where(ok, nx, x), torch.where(ok, ny, y),
            torch.where(ok, kick.to(x.dtype), -1), ok)


def _remove_rows(board: torch.Tensor, remove: torch.Tensor) -> torch.Tensor:
    """Drop the rows where remove (N, H) is true; rows above fall, empty rows enter at the top."""
    rows = torch.arange(H, device=board.device).expand_as(remove)
    order = torch.argsort(remove.to(torch.int64) * H + rows, dim=1)  # kept rows first, in order
    out = board.gather(1, order.unsqueeze(-1).expand(-1, -1, W))
    kept = (~remove).sum(1, keepdim=True)
    return torch.where((rows < kept).unsqueeze(-1), out, torch.zeros_like(out))


def _zen_clear(b: Batch, mask: torch.Tensor) -> Batch:
    remove = torch.zeros(b.n, H, dtype=torch.bool, device=b.device)
    remove[:, :E.ZEN_CLEAR_ROWS] = True
    board = torch.where(mask.view(-1, 1, 1), _remove_rows(b.board, remove), b.board)
    return replace(b, board=board, zen_clears=b.zen_clears + mask.to(torch.int64))


# ---------------------------------------------------------------------------- spawn / hold / lock

def _place_new_piece(b: Batch, mask: torch.Tensor, t: torch.Tensor) -> Batch:
    """Step mode has no buffered input: spawn at the origin, then drop one row if free."""
    sx, sy = on("SPAWN_X", b.device)[t], on("SPAWN_Y", b.device)[t]
    zero = torch.zeros_like(t)
    lower = can_place(b.board, t, zero, sx, sy - 1)
    y = torch.where(lower, sy - 1, sy)
    return replace(
        b,
        piece=torch.where(mask, t, b.piece), rot=torch.where(mask, zero, b.rot),
        x=torch.where(mask, sx, b.x), y=torch.where(mask, y, b.y),
        last_rot=b.last_rot & ~mask, last_kick=torch.where(mask, -1, b.last_kick),
    )


def _end(b: Batch, mask: torch.Tensor, code: int) -> Batch:
    return replace(b, outcome=torch.where(mask, code, b.outcome), piece=torch.where(mask, 0, b.piece))


def spawn(b: Batch, mask: torch.Tensor) -> Batch:
    """Engine.spawn for games in mask, with Zen's clear-and-retry (up to 4 times)."""
    pending = mask
    for attempt in range(5):
        t = queue_at(b, b.next_index)
        b = replace(b, next_index=b.next_index + pending.to(torch.int64))
        zero = torch.zeros_like(t)
        fits = can_place(b.board, t, zero, on("SPAWN_X", b.device)[t], on("SPAWN_Y", b.device)[t])
        b = _place_new_piece(b, pending & fits, t)
        failed = pending & ~fits
        retry = failed & (b.mode == ZEN) & (attempt < 4)
        b = _end(b, failed & ~retry, LOST_BLOCK_OUT)
        b = _zen_clear(b, retry)
        b = replace(b, next_index=b.next_index - retry.to(torch.int64))
        pending = retry
        if not bool(pending.any()):
            break
    return b


def hold_now(b: Batch) -> tuple[Batch, torch.Tensor]:
    """Step-mode hold. Returns the new batch and where hold was allowed (elsewhere unchanged)."""
    ok = (b.piece != 0) & b.allow_hold & ~b.hold_used & (b.outcome == 0)
    previous = b.hold
    h = replace(b, hold=torch.where(ok, b.piece, b.hold), hold_used=b.hold_used | ok,
                piece=torch.where(ok, 0, b.piece))
    empty = ok & (previous == 0)
    swap = ok & (previous != 0)
    h = spawn(h, empty)
    zero = torch.zeros_like(previous)
    fits = can_place(h.board, previous, zero, on("SPAWN_X", b.device)[previous], on("SPAWN_Y", b.device)[previous])
    h = _end(h, swap & ~fits, LOST_BLOCK_OUT)
    h = _place_new_piece(h, swap & fits, previous)
    return h, ok


def _occupied(board, x, y):
    """Out of the side walls or floor counts as occupied; above the board does not."""
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    idx = (y.clamp(0, H - 1) * W + x.clamp(0, W - 1))
    cell = board.view(board.shape[0], H * W).gather(1, idx) != 0
    return torch.where(inside, cell, (x < 0) | (x >= W) | (y < 0))


def detect_spin(b: Batch) -> torch.Tensor:
    """0 none, 1 mini, 2 full (Engine.detectSpin)."""
    cx, cy = b.x + 1, b.y + 1
    dxs = torch.tensor([-1, 1, -1, 1], device=b.device)
    dys = torch.tensor([-1, -1, 1, 1], device=b.device)
    corner = _occupied(b.board, cx.unsqueeze(1) + dxs, cy.unsqueeze(1) + dys)  # (N, 4): BL, BR, TL, TR
    # Front corners per rotation: 0 -> TL,TR; 1 -> BR,TR; 2 -> BL,BR; 3 -> BL,TL.
    front_idx = torch.tensor([[2, 3], [1, 3], [0, 1], [0, 2]], device=b.device)[b.rot & 3]
    front = corner.gather(1, front_idx).sum(1) == 2
    three = corner.sum(1) >= 3
    eligible = (b.piece == T_PIECE) & b.last_rot & three
    full = front | (b.last_kick == 4)
    return torch.where(eligible, torch.where(full, 2, 1), 0)


def lock(b: Batch) -> Batch:
    """Engine.lockPiece in step mode, for every game with an active piece."""
    active = (b.piece != 0) & (b.outcome == 0)
    one = active.to(torch.int64)
    level = torch.where(b.mode == MARATHON, torch.clamp(b.speed + b.lines // 10, max=15), b.speed)
    spin = torch.where(active, detect_spin(b), 0)

    cx, cy = _cells(b.piece, b.rot, b.x, b.y)
    idx = cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)
    flat = b.board.view(b.n, H * W).clone()
    values = torch.where(active.unsqueeze(1), b.piece.unsqueeze(1), flat.gather(1, idx).to(torch.int64))
    flat.scatter_(1, idx, values.to(torch.int8))
    board = flat.view(b.n, H, W)
    top_reached = active & (cy >= VISIBLE).all(1)

    full = (board != 0).all(2) & active.unsqueeze(1)
    n = full.sum(1)
    board = _remove_rows(board, full)

    was_b2b = b.b2b
    difficult = (n == 4) | ((spin != 0) & (n > 0))
    line_pts = on("LINE_POINTS", b.device)[n.clamp(max=4)]
    full_pts = on("SPIN_FULL_POINTS", b.device)[n.clamp(max=4)]
    mini_pts = on("SPIN_MINI_POINTS", b.device)[n.clamp(max=2)]
    points = torch.where(spin == 2, full_pts, torch.where(spin == 1, mini_pts, line_pts)) * level
    points = torch.where(difficult & was_b2b & (points > 0), points * 3 // 2, points)
    cleared = n > 0
    combo = torch.where(cleared, b.combo + 1, -1)
    streak = torch.where(cleared, b.streak + 1, 0)
    points = points + torch.where(cleared & (combo >= 1), 50 * combo * level, 0)
    b2b = torch.where(cleared, difficult, was_b2b)
    perfect = cleared & (board == 0).flatten(1).all(1)
    pc_pts = on("PERFECT_POINTS", b.device)[(n - 1).clamp(0, 3)] * level + torch.where((n == 4) & was_b2b, 3200, 0)
    points = points + torch.where(perfect, pc_pts, 0)

    out = replace(
        b,
        board=torch.where(active.view(-1, 1, 1), board, b.board),
        piece=torch.where(active, 0, b.piece),
        last_rot=b.last_rot & ~active, last_kick=torch.where(active, -1, b.last_kick),
        hold_used=b.hold_used & ~active,
        combo=torch.where(active, combo, b.combo),
        streak=torch.where(active, streak, b.streak),
        max_streak=torch.where(active, torch.maximum(b.max_streak, streak), b.max_streak),
        b2b=torch.where(active, b2b, b.b2b),
        score=b.score + torch.where(active, points, 0),
        lines=b.lines + n,
        pieces=b.pieces + one,
        quads=b.quads + (n == 4).to(torch.int64),
        tspins=b.tspins + ((spin == 2) & cleared).to(torch.int64),
        perfect_clears=b.perfect_clears + perfect.to(torch.int64),
    )
    zen = out.mode == ZEN
    out = _zen_clear(out, top_reached & zen)
    won = active & (out.objective_lines > 0) & (out.lines >= out.objective_lines)
    out = _end(out, won, OUTCOME_WON)
    out = _end(out, active & ~won & ~zen & top_reached, LOST_LOCK_OUT)
    return out


def lock_and_spawn(b: Batch) -> Batch:
    locked = lock(b)
    return spawn(locked, (locked.outcome == 0) & (b.piece != 0))


# ---------------------------------------------------------------------------- placements

@dataclass(frozen=True)
class Slots:
    """The A candidate placements of every game: final pose and validity, (N, A) each."""
    valid: torch.Tensor
    hold: torch.Tensor
    piece: torch.Tensor
    rot: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    last_rot: torch.Tensor
    last_kick: torch.Tensor
    lines: torch.Tensor | None = None  # filled by afterstates()
    bases: tuple[Batch, Batch] | None = None


def _drop_rows(board, piece, rot, x, y):
    """Rows each (N, K) pose can fall straight down (poses must already fit)."""
    n = board.shape[0]
    rows = torch.arange(H, device=board.device).view(1, H, 1)
    occ_row = torch.where(board != 0, rows, -1)
    highest = torch.cummax(occ_row, dim=1).values  # highest occupied row <= r
    below = torch.cat([torch.full((n, 1, W), -1, device=board.device, dtype=highest.dtype), highest[:, :-1]], 1)
    cx, cy = _cells(piece, rot, x, y)  # (N, K, 4)
    idx = (cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)).view(n, -1)
    under = below.reshape(n, H * W).gather(1, idx).view(cx.shape)
    return (cy - under - 1).min(-1).values


def cat(a: Batch, b: Batch) -> Batch:
    return Batch(**{f.name: torch.cat([getattr(a, f.name), getattr(b, f.name)]) for f in fields(a)})


def slots(b: Batch) -> Slots:
    """Hard-drop placements: [hold] -> rotations at spawn -> shifts -> hard drop, as fixed slots.

    The no-hold and hold alternatives run as one stacked batch of 2N rows (row h*N + n)."""
    device = b.device
    n = b.n
    held, hold_ok = hold_now(b)
    both = cat(b, held)
    ok = torch.cat([(b.piece != 0) & (b.outcome == 0), hold_ok & (held.outcome == 0) & (held.piece != 0)])
    xs = torch.arange(XS.start, XS.stop, device=device)
    anchor, shape_id = on("ANCHOR", device), on("SHAPE_ID", device)
    piece, board = both.piece, both.board
    # Rotation states reached by each sequence: "", "c", "cc" (= "c" then "c"), "w".
    r1 = try_rotate(board, piece, both.rot, both.x, both.y, 1)
    r2 = try_rotate(board, piece, r1[0], r1[1], r1[2], 1)
    rw = try_rotate(board, piece, both.rot, both.x, both.y, -1)
    one = torch.ones_like(ok)
    states = [
        (both.rot, both.x, both.y, both.last_kick, both.last_rot, ok),
        (r1[0], r1[1], r1[2], r1[3], one, ok & r1[4]),
        (r2[0], r2[1], r2[2], r2[3], one, ok & r1[4] & r2[4]),
        (rw[0], rw[1], rw[2], rw[3], one, ok & rw[4]),
    ]
    rot = torch.stack([st[0] for st in states], 1)  # (2N, 4)
    x0 = torch.stack([st[1] for st in states], 1)
    y0 = torch.stack([st[2] for st in states], 1)
    kick = torch.stack([st[3] for st in states], 1)
    lr = torch.stack([st[4] for st in states], 1)
    okr = torch.stack([st[5] for st in states], 1)

    shape = (2 * n, 4, NX)
    p = piece.view(-1, 1, 1).expand(shape)
    r3, y3 = rot.unsqueeze(2).expand(shape), y0.unsqueeze(2).expand(shape)
    x3 = xs.view(1, 1, -1).expand(shape)
    flat = lambda t: t.reshape(2 * n, -1)  # noqa: E731
    blocked = (~can_place(board, flat(p), flat(r3), flat(x3), flat(y3))).view(shape).to(torch.int64)
    i0 = (x0 - XS.start).clamp(0, NX - 1).unsqueeze(2)
    cb = blocked.cumsum(2)
    cb_excl = cb - blocked
    idx = torch.arange(NX, device=device).view(1, 1, -1)
    right = cb - cb_excl.gather(2, i0)
    left = cb.gather(2, i0) - cb_excl
    valid = (torch.where(idx >= i0, right, left) == 0) & okr.unsqueeze(2)
    drop = _drop_rows(board, flat(p), flat(r3), flat(x3), flat(y3)).view(shape).clamp(min=0)
    fy = y3 - drop
    moved = (x3 != x0.unsqueeze(2)) | (drop > 0)
    last_rot = lr.unsqueeze(2) & ~moved
    last_kick = torch.where(moved, -1, kick.unsqueeze(2))
    a = anchor[p, r3 & 3]
    sig = shape_id[p, r3 & 3] * 1000 + (fy + a[..., 1]) * W + (x3 + a[..., 0])
    # A placement duplicates one from an earlier rotation sequence when it covers the same cells.
    dup = torch.zeros_like(valid)
    for q in range(1, 4):
        same = (sig[:, q].unsqueeze(2) == sig[:, :q].reshape(2 * n, 1, -1)) & valid[:, :q].reshape(2 * n, 1, -1)
        dup[:, q] = same.any(2)
    valid = valid & ~dup

    def arrange(t: torch.Tensor) -> torch.Tensor:  # (2N, 4, NX) -> (N, A) in slot order
        return t.reshape(2, n, 4 * NX).permute(1, 0, 2).reshape(n, A)

    hold = torch.cat([torch.zeros(n, dtype=torch.int64, device=device),
                      torch.ones(n, dtype=torch.int64, device=device)]).view(-1, 1, 1).expand(shape)
    return Slots(valid=arrange(valid), hold=arrange(hold), piece=arrange(p), rot=arrange(r3), x=arrange(x3),
                 y=arrange(fy), last_rot=arrange(last_rot), last_kick=arrange(last_kick), bases=(b, held))


def _pre_lock(s: Slots, index: torch.Tensor) -> Batch:
    """(N, K) slot indices -> (N*K) batch with the piece at its final pose, ready to lock."""
    n, k = index.shape
    g = lambda t: t.gather(1, index).reshape(-1)  # noqa: E731
    hold = g(s.hold).bool()
    rep = lambda t: t.repeat_interleave(k, 0)  # noqa: E731
    b0, b1 = s.bases[0].map(rep), s.bases[1].map(rep)
    base = where(hold, b1, b0)
    return replace(base, piece=g(s.piece), rot=g(s.rot), x=g(s.x), y=g(s.y),
                   last_rot=g(s.last_rot), last_kick=g(s.last_kick))


def step(b: Batch, action: torch.Tensor, s: Slots | None = None) -> Batch:
    """Play slot `action` (N,) in every game; games already over are left as they are."""
    s = s if s is not None else slots(b)
    chosen_valid = s.valid.gather(1, action.unsqueeze(1)).squeeze(1)
    if not bool((chosen_valid | (b.outcome != 0)).all()):
        raise ValueError("invalid action for a game in progress")
    nxt = lock_and_spawn(_pre_lock(s, action.unsqueeze(1)))
    return where(b.outcome == 0, nxt, b)


def afterstates(b: Batch, s: Slots | None = None) -> tuple[Slots, Batch]:
    """Every slot locked and the next piece spawned: an (N*A) batch (invalid slots are junk)."""
    s = s if s is not None else slots(b)
    index = torch.arange(A, device=b.device).unsqueeze(0).expand(b.n, -1)
    return s, lock_and_spawn(_pre_lock(s, index))


@dataclass(frozen=True)
class Afterstates:
    """Only the valid slots, flattened: row k is game `game[k]`, slot `slot[k]`."""
    game: torch.Tensor   # (K,)
    slot: torch.Tensor   # (K,)
    pre: Batch           # (K) the piece at its final pose, before locking
    after: Batch         # (K) locked, lines cleared, next piece spawned


def valid_afterstates(b: Batch, s: Slots | None = None) -> tuple[Slots, Afterstates]:
    """Like `afterstates`, but only for valid slots (about 40 of 88), so roughly twice as cheap."""
    s = s if s is not None else slots(b)
    game, slot = s.valid.nonzero(as_tuple=True)
    hold = s.hold[game, slot].bool()
    base = where(hold, s.bases[1].take(game), s.bases[0].take(game))
    pick = lambda t: t[game, slot]  # noqa: E731
    pre = replace(base, piece=pick(s.piece), rot=pick(s.rot), x=pick(s.x), y=pick(s.y),
                  last_rot=pick(s.last_rot), last_kick=pick(s.last_kick))
    return s, Afterstates(game, slot, pre, lock_and_spawn(pre))
