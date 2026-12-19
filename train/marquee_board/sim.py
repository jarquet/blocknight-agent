"""Batched Marquee Board simulator on torch, for training (ADR 0011).

It plays the game's Marquee Board rules (game-mod/block-night, the agent-api branch of the Block Night
fork) with hard drops only: a placement is a choice of hold or not, a rotation reached at the spawn position without a wall kick, a run of shifts at
the spawn row, and a hard drop. Every cell of a piece's path must be free, as in the game. The board is
20 wide and 80 tall (40 visible), and topping out removes the bottom 7 rows instead of ending the game:

* a piece that locks entirely at y >= 40 (lock out), or
* a piece that cannot spawn (up to four times in a row; a fifth is a block out, which ends the game).

Full rows clear as usual; with column 19 kept empty that never happens.

Unlike the game, the 12-piece bags are shuffled by sorting hashed keys, not by Fisher-Yates: training
only needs a random 12-bag, and the phone reads the real queue from the game.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch

from sim.reference import pieces as P
from sim.reference.pieces import PieceType
from sim.vectorized.rng import _GAMMA, _next

W = 20
H = 80
VISIBLE = 40
CLEAR_ROWS = 7
N_PIECES = 12
NAMES = [t.name for t in PieceType] + ["MONO", "DOMINO", "TRI_I", "TRI_V", "SPLIT"]
SMALL_ROWS = {  # the game's 3x3 spawn boxes (core/model/Piece.kt), top row first
    "MONO": ("...", ".X.", "..."),
    "DOMINO": ("...", ".XX", "..."),
    "TRI_I": ("...", "XXX", "..."),
    "TRI_V": (".X.", ".XX", "..."),
    "SPLIT": ("...", "X.X", "..."),
}
HOLD_EMPTY = N_PIECES


def _small_cells(rows) -> list[list[tuple[int, int]]]:
    cells = [(c, 2 - r) for r, text in enumerate(rows) for c, ch in enumerate(text) if ch == "X"]
    out = []
    for _ in range(4):
        out.append(cells)
        cells = [(dy + 1, -(dx) + 1) for dx, dy in ((x - 1, y - 1) for x, y in cells)]
    return out


def _tables():
    dx = torch.zeros(N_PIECES, 4, 4, dtype=torch.int64)
    dy = torch.zeros(N_PIECES, 4, 4, dtype=torch.int64)
    ok = torch.zeros(N_PIECES, 4, 4, dtype=torch.bool)
    for i, name in enumerate(NAMES):
        for r in range(4):
            cells = list(P.cells(PieceType[name], r)) if i < 7 else _small_cells(SMALL_ROWS[name])[r]
            for c, (x, y) in enumerate(cells):
                dx[i, r, c], dy[i, r, c], ok[i, r, c] = x, y, True
            for c in range(len(cells), 4):  # pad with the first cell, masked out by `ok`
                dx[i, r, c], dy[i, r, c] = cells[0]
    spawn_x = torch.tensor([(4 if n == "O" else 3) + (W - 10) // 2 for n in NAMES])
    spawn_y = torch.tensor([(20 if n == "O" else 19) + VISIBLE - 20 for n in NAMES])
    return dx, dy, ok, spawn_x, spawn_y


DX, DY, OK, SPAWN_X, SPAWN_Y = _tables()


def _distinct() -> torch.Tensor:
    """(12, 4): False for a rotation whose cells are a translation of a lower rotation's (no new placements)."""
    out = torch.ones(N_PIECES, 4, dtype=torch.bool)
    for i in range(N_PIECES):
        seen = []
        for r in range(4):
            cs = sorted((int(DX[i, r, c]), int(DY[i, r, c])) for c in range(4) if OK[i, r, c])
            norm = tuple((x - cs[0][0], y - cs[0][1]) for x, y in cs)
            out[i, r] = norm not in seen
            seen.append(norm)
    return out


DISTINCT = _distinct()
XS = torch.arange(-2, W)  # candidate origins: pieces whose cells start at dx = 2 can sit at x = -2
SLOTS = 2 * 4 * len(XS)   # hold or not, rotation, x


def piece_at(seed: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Piece (0..11) number `index` of the game with this seed: 12-piece bags."""
    bag = index // N_PIECES
    j = torch.arange(N_PIECES, device=seed.device)
    keys = _next((seed + bag * _GAMMA).unsqueeze(-1) * 31 + j * 0x9E3779B1)[1]
    perm = keys.argsort(-1)
    return perm.gather(-1, (index % N_PIECES).unsqueeze(-1)).squeeze(-1)


@dataclass
class Batch:
    board: torch.Tensor       # (N, H, W) bool
    piece: torch.Tensor       # (N,) active piece 0..11
    rot: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    hold: torch.Tensor        # 0..11, HOLD_EMPTY = none
    hold_used: torch.Tensor   # bool
    next_index: torch.Tensor  # queue index of the next piece to spawn
    seed: torch.Tensor
    zen_clears: torch.Tensor
    lines: torch.Tensor
    pieces: torch.Tensor
    outcome: torch.Tensor     # 0 playing, 10 block out

    @property
    def n(self) -> int:
        return self.board.shape[0]

    @property
    def device(self):
        return self.board.device

    def take(self, idx: torch.Tensor) -> "Batch":
        return Batch(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})


def where(mask: torch.Tensor, a: Batch, b: Batch) -> Batch:
    out = {}
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        m = mask.view(-1, *([1] * (x.dim() - 1)))
        out[f.name] = torch.where(m, x, y)
    return Batch(**out)


def cells(piece, rot, x, y):
    """(K,) pieces -> (K, 4) cell x, y and a mask of real cells."""
    d = piece.device
    p, r = piece, rot & 3
    return x.unsqueeze(1) + DX.to(d)[p, r], y.unsqueeze(1) + DY.to(d)[p, r], OK.to(d)[p, r]


def fits(board: torch.Tensor, piece, rot, x, y) -> torch.Tensor:
    cx, cy, ok = cells(piece, rot, x, y)
    inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    k = torch.arange(board.shape[0], device=board.device).unsqueeze(1)
    hit = board[k, cy.clamp(0, H - 1), cx.clamp(0, W - 1)]
    return ((inside & ~hit) | ~ok).all(1)


def _fits_row(board: torch.Tensor, piece: torch.Tensor, rot: int, y: torch.Tensor) -> torch.Tensor:
    """(N, len(XS)): whether the piece fits at each x of XS on row y."""
    d = board.device
    r = torch.full_like(piece, rot)
    cx = XS.to(d).view(1, -1, 1) + DX.to(d)[piece, r].unsqueeze(1)          # (N, nx, 4)
    cy = (y.unsqueeze(1) + DY.to(d)[piece, r]).unsqueeze(1).expand_as(cx)
    ok = OK.to(d)[piece, r].unsqueeze(1).expand_as(cx)
    inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    k = torch.arange(board.shape[0], device=d).view(-1, 1, 1).expand_as(cx)
    hit = board[k, cy.clamp(0, H - 1), cx.clamp(0, W - 1)]
    return ((inside & ~hit) | ~ok).all(2)


def remove_rows(board: torch.Tensor, remove: torch.Tensor) -> torch.Tensor:
    """Remove the rows marked in `remove` (N, H) and drop the rest down."""
    y = torch.arange(H, device=board.device)
    order = (remove.long() * H + y).argsort(1)  # kept rows first, in order
    out = board.gather(1, order.unsqueeze(2).expand(-1, -1, W))
    kept = (~remove).sum(1, keepdim=True)
    return out & (y < kept).unsqueeze(2)


def _zen_clear(b: Batch, mask: torch.Tensor) -> Batch:
    rm = torch.zeros(b.n, H, dtype=torch.bool, device=b.device)
    rm[:, :CLEAR_ROWS] = mask.unsqueeze(1)
    return replace(b, board=remove_rows(b.board, rm), zen_clears=b.zen_clears + mask.long())


def spawn(b: Batch, mask: torch.Tensor) -> Batch:
    """Spawn the next queued piece where `mask`; a blocked spawn clears 7 rows, up to four times."""
    for attempt in range(5):
        t = piece_at(b.seed, b.next_index)
        sx, sy = SPAWN_X.to(b.device)[t], SPAWN_Y.to(b.device)[t]
        ok = fits(b.board, t, torch.zeros_like(t), sx, sy)
        go = mask & ok
        lower = go & fits(b.board, t, torch.zeros_like(t), sx, sy - 1)
        b = replace(b, piece=torch.where(go, t, b.piece), rot=torch.where(go, 0, b.rot),
                    x=torch.where(go, sx, b.x), y=torch.where(go, sy - lower.long(), b.y),
                    next_index=b.next_index + go.long(), hold_used=b.hold_used & ~go)
        mask = mask & ~ok
        if not bool(mask.any()):
            return b
        if attempt < 4:
            b = _zen_clear(b, mask)
    return replace(b, outcome=torch.where(mask, 10, b.outcome))


def reset(seeds: torch.Tensor) -> Batch:
    n, d = seeds.shape[0], seeds.device
    z = torch.zeros(n, dtype=torch.int64, device=d)
    b = Batch(board=torch.zeros(n, H, W, dtype=torch.bool, device=d), piece=z, rot=z, x=z, y=z,
              hold=z + HOLD_EMPTY, hold_used=z.bool(), next_index=z, seed=seeds, zen_clears=z, lines=z,
              pieces=z, outcome=z)
    return spawn(b, torch.ones(n, dtype=torch.bool, device=d))


def reset_rows(b: Batch, mask: torch.Tensor, seeds: torch.Tensor) -> Batch:
    return where(mask, reset(seeds), b)


@dataclass
class Afterstates:
    game: torch.Tensor   # (K,) which game
    slot: torch.Tensor   # (K,) index in 0..SLOTS-1
    pre: Batch           # the piece placed (piece/rot/x/y at its landing spot), board before locking
    after: Batch         # after lock, clears and the next spawn


def _slot_grid(b: Batch):
    """Per game: the (hold, rot, x) grid of placements and whether each is reachable."""
    n, d = b.n, b.device
    nx = len(XS)
    # The piece each half of the grid places, and the state it starts from.
    held_empty = b.hold == HOLD_EMPTY
    alt = torch.where(held_empty, piece_at(b.seed, b.next_index), b.hold)
    piece = torch.stack([b.piece, alt], 1)                                   # (N, 2)
    can = torch.stack([torch.ones_like(b.hold_used), ~b.hold_used], 1)       # hold needs hold unused
    sx = torch.stack([b.x, SPAWN_X.to(d)[alt]], 1)
    sy = torch.stack([b.y, SPAWN_Y.to(d)[alt]], 1)
    # A held-in piece spawns and drops a row, as in the game, if there is room.
    def fit(h, r, x, y):
        return fits(b.board, piece[:, h], torch.full((n,), r, device=d), x, y)
    at_spawn = fit(1, 0, sx[:, 1], sy[:, 1])  # the game spawns a held-in piece only where it fits
    low = at_spawn & fit(1, 0, sx[:, 1], sy[:, 1] - 1)
    sy = torch.stack([sy[:, 0], sy[:, 1] - low.long()], 1)
    spawn_ok = torch.stack([torch.ones(n, dtype=torch.bool, device=d), at_spawn], 1) & can
    reach = torch.zeros(n, 2, 4, nx, dtype=torch.bool, device=d)
    for h in range(2):
        at = [fit(h, r, sx[:, h], sy[:, h]) for r in range(4)]
        # Rotations from the active piece's current rotation (0 at spawn): CW once, twice, or CCW once.
        rot_ok = [at[0], at[1], at[2] & (at[1] | at[3]), at[3]]
        for r in range(4):
            f = _fits_row(b.board, piece[:, h], r, sy[:, h])
            # Path: every x between the spawn x and the target must fit.
            si = (sx[:, h] - XS[0]).clamp(0, nx - 1)
            idx = torch.arange(nx, device=d).unsqueeze(0)
            right = torch.where(idx >= si.unsqueeze(1), f, torch.ones_like(f)).cumprod(1).bool()
            left = torch.where(idx <= si.unsqueeze(1), f, torch.ones_like(f)).flip(1).cumprod(1).flip(1).bool()
            path = torch.where(idx >= si.unsqueeze(1), right, left)
            distinct = DISTINCT.to(d)[piece[:, h], r]
            reach[:, h, r] = path & (rot_ok[r] & spawn_ok[:, h] & distinct).unsqueeze(1)
    # A rotation already at the piece's rotation: only the active piece can be mid-rotation (never, at spawn).
    return piece, sx, sy, reach


def _below(board: torch.Tensor) -> torch.Tensor:
    """(N, H + 1, W): the highest filled row below y in each column, -1 if none."""
    y = torch.arange(H, device=board.device).view(1, H, 1)
    top = torch.where(board, y, torch.full_like(y, -1)).cummax(1).values
    return torch.cat([torch.full_like(top[:, :1], -1), top], 1)


def afterstates(b: Batch) -> Afterstates:
    d = b.device
    nx = len(XS)
    piece, sx, sy, reach = _slot_grid(b)
    reach &= (b.outcome == 0).view(-1, 1, 1, 1)
    game, h, r, xi = reach.nonzero(as_tuple=True)
    slot = (h * 4 + r) * nx + xi
    pc = piece[game, h]
    x = XS.to(d)[xi]
    y0 = sy[game, h]
    rot = r
    # Hard drop: the highest filled cell below each of the piece's cells stops it.
    cx, cy, ok = cells(pc, rot, x, y0)
    below = _below(b.board)[game.unsqueeze(1).expand_as(cx), cy.clamp(0, H), cx.clamp(0, W - 1)]
    drop = torch.where(ok, cy - below - 1, torch.full_like(cy, 10 ** 6)).amin(1)
    y = y0 - drop
    # The state each placement starts from.
    base = b.take(game)
    used_hold = h == 1
    new_hold = torch.where(used_hold, base.piece, base.hold)
    next_index = base.next_index + (used_hold & (base.hold == HOLD_EMPTY)).long()
    pre = replace(base, piece=pc, rot=rot, x=x, y=y, hold=new_hold, hold_used=base.hold_used | used_hold,
                  next_index=next_index)
    return Afterstates(game=game, slot=slot, pre=pre, after=lock(pre))


def lock(pre: Batch) -> Batch:
    """Lock the placed piece: line clears, then a top-out clear, then the next spawn."""
    cx, cy, ok = cells(pre.piece, pre.rot, pre.x, pre.y)
    k = torch.arange(pre.n, device=pre.device).unsqueeze(1).expand_as(cx)
    board = pre.board.clone()
    board[k[ok], cy[ok], cx[ok]] = True
    full = board.all(2)
    lines = full.sum(1)
    board = remove_rows(board, full)
    top_out = torch.where(ok, cy >= VISIBLE, torch.ones_like(ok)).all(1)
    b = replace(pre, board=board, lines=pre.lines + lines, pieces=pre.pieces + 1, hold_used=torch.zeros_like(pre.hold_used))
    b = _zen_clear(b, top_out)
    return spawn(b, torch.ones(b.n, dtype=torch.bool, device=b.device))


def step(b: Batch, aft: Afterstates, choice: torch.Tensor) -> Batch:
    """Play afterstate `choice[i]` (an index into aft) in game i."""
    return where(torch.ones(b.n, dtype=torch.bool, device=b.device), aft.after.take(choice), b)


def render(board: torch.Tensor, rows: int = VISIBLE) -> str:
    return "\n".join("".join("#" if bool(board[y, x]) else "." for x in range(W)) for y in range(rows - 1, -1, -1))
