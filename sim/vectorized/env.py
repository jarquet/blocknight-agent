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
    )
    return spawn(b, torch.ones(n, dtype=torch.bool, device=device))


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
    ok = torch.zeros_like(piece, dtype=torch.bool)
    nx, ny, kick = x.clone(), y.clone(), torch.full_like(x, -1)
    for k in range(5):
        cx, cy = x + kicks[..., k, 0], y + kicks[..., k, 1]
        fits = can_place(board, piece, to, cx, cy) & ~ok & (piece != O_PIECE)
        nx, ny = torch.where(fits, cx, nx), torch.where(fits, cy, ny)
        kick = torch.where(fits, k, kick)
        ok = ok | fits
    return torch.where(ok, to, rot), nx, ny, kick, ok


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
        t = rng.piece_at(b.seed, b.opening, b.opening_len, b.next_index)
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


def slots(b: Batch) -> Slots:
    """Hard-drop placements: [hold] -> rotations at spawn -> shifts -> hard drop, as fixed slots."""
    device = b.device
    held, hold_ok = hold_now(b)
    bases = (b, held)
    oks = ((b.piece != 0) & (b.outcome == 0), hold_ok & (held.outcome == 0) & (held.piece != 0))
    xs = torch.arange(XS.start, XS.stop, device=device)
    out = {k: [] for k in ("valid", "hold", "piece", "rot", "x", "y", "last_rot", "last_kick", "sig")}
    anchor, shape_id = on("ANCHOR", device), on("SHAPE_ID", device)
    for h, (base, ok) in enumerate(zip(bases, oks)):
        sigs_so_far = []
        for seq in ROTATION_SEQUENCES:
            rot, x, y, kick, lr, ok_r = base.rot, base.x, base.y, base.last_kick, base.last_rot, ok
            for token in seq:
                rot, x, y, k, fits = try_rotate(base.board, base.piece, rot, x, y, 1 if token == "c" else -1)
                ok_r = ok_r & fits
                kick, lr = k, torch.ones_like(lr)
            p = base.piece.unsqueeze(1).expand(-1, NX)
            r2, y2 = rot.unsqueeze(1).expand(-1, NX), y.unsqueeze(1).expand(-1, NX)
            x2 = xs.unsqueeze(0).expand(b.n, -1)
            blocked = ~can_place(base.board, p, r2, x2, y2)
            i0 = (x - XS.start).clamp(0, NX - 1).unsqueeze(1)
            cb = blocked.to(torch.int64).cumsum(1)
            cb_excl = cb - blocked.to(torch.int64)
            idx = torch.arange(NX, device=device).unsqueeze(0)
            right = cb - cb_excl.gather(1, i0)
            left = cb.gather(1, i0) - cb_excl
            reach = torch.where(idx >= i0, right, left) == 0
            valid = reach & ok_r.unsqueeze(1)
            drop = _drop_rows(base.board, p, r2, x2, y2).clamp(min=0)
            fy = y2 - drop
            moved = (x2 != x.unsqueeze(1)) | (drop > 0)
            last_rot = lr.unsqueeze(1) & ~moved
            last_kick = torch.where(moved, -1, kick.unsqueeze(1))
            a = anchor[p, r2 & 3]
            sig = shape_id[p, r2 & 3] * 1000 + (fy + a[..., 1]) * W + (x2 + a[..., 0])
            dup = torch.zeros_like(valid)
            for prev_sig, prev_valid in sigs_so_far:
                dup |= ((sig.unsqueeze(2) == prev_sig.unsqueeze(1)) & prev_valid.unsqueeze(1)).any(2)
            valid = valid & ~dup
            sigs_so_far.append((sig, valid))
            for k, v in (("valid", valid), ("hold", torch.full_like(x2, h)), ("piece", p), ("rot", r2),
                         ("x", x2), ("y", fy), ("last_rot", last_rot), ("last_kick", last_kick)):
                out[k].append(v)
    cat = {k: torch.cat(v, 1) for k, v in out.items() if k != "sig"}
    return Slots(**cat, bases=bases)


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
