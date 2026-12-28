"""One game between a Player and a dealer, batched: who picks, the penalty rule, and the Player's moves.

Turn order (BLOCKNIGHT_ADVERSARY.md, section 2). A turn starts after the Player's last piece has locked and
the old Next has become active. `Arena.deal` fills Next: the dealer picks, or the Player does during a
penalty. `Arena.play` then places the active piece. In the first turn Next is already there, from the bag.

Every game uses the writable queue, also the 7-bag ones: the bag dealer reads the seeded bag at the open
position, which gives exactly the seeded sequence.

The Player's values reach about 40, where bf16 resolves only 0.25, so the heads always run in fp32. The
convolutions run in fp32 for reported results (`EXACT`, the default) and in half precision while
training, which is 2.4 times faster and changes the values by less than 0.001.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from sim.vectorized import env as V, rng
from sim.vectorized.chance import make_rules
from sim.vectorized.penalty import SHAPES, PenaltyConfig, PenaltyRules
from sim.vectorized.tables import on
from train.value_rl.model import encode as encode_player

from .model import encode as encode_adversary

PAD = 8192
EXACT = True  # the trainers switch this off


def pad_to(t: torch.Tensor, k: int) -> torch.Tensor:
    return t if t.shape[0] == k else torch.cat([t, t.new_zeros(k - t.shape[0], *t.shape[1:])])


def padded(k: int) -> int:
    """Few distinct batch sizes, so cuDNN does not re-tune for every new shape."""
    return -(-k // PAD) * PAD if k > PAD // 2 else 1 << max(6, (k - 1).bit_length())


# ---------------------------------------------------------------------------- the Player

def features(net, board: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    """Flattened convolution output in fp32; `dtype` is the precision of the convolutions (None = fp32)."""
    with torch.autocast(board.device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        h = net.conv(board.contiguous(memory_format=torch.channels_last))
    return h.flatten(1).float()


def fast_dtype(device: torch.device) -> torch.dtype | None:
    return None if EXACT or device.type != "cuda" else torch.float16


@torch.no_grad()
def values(net, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
    k = board.shape[0]
    h = features(net, pad_to(board, padded(k)), fast_dtype(board.device))[:k]
    out = net.head(torch.cat([h, ctx], 1))
    return out.squeeze(1) if out.shape[1] == 1 else out


def topped_out(b: V.Batch) -> torch.Tensor:
    """ADR 0003: the first Zen wipe or loss. Games restart there, so zen_clears is 0 before it."""
    return (b.zen_clears > 0) | (b.outcome >= 10)


def scatter_max(q: torch.Tensor, game: torch.Tensor, n: int) -> torch.Tensor:
    return torch.full((n,), -1e9, device=q.device).scatter_reduce(0, game, q, "amax")


@torch.no_grad()
def penalty_values(net, gamma: float, b: V.Batch) -> torch.Tensor:
    """(N, 7): the Player's best placement value if each shape were Next.

    The board after a placement does not depend on Next, so the convolutions run once and the head seven
    times. The exception is a possible first hold, which would place Next itself: those games (hold still
    empty) are expanded seven times instead."""
    out = torch.zeros(b.n, SHAPES, device=b.device)
    empty = b.hold == 0
    rows = (~empty).nonzero().flatten()
    if len(rows):
        c = b.take(rows)
        c = V.deal(c, torch.full_like(c.piece, V.O_PIECE), torch.ones_like(c.dealt))  # any piece: not used
        s = V.slots(c)
        game, slot = s.valid.nonzero(as_tuple=True)
        base = V.where(s.hold[game, slot].bool(), s.bases[1].take(game), s.bases[0].take(game))
        pick = lambda t: t[game, slot]  # noqa: E731
        locked = V.lock(V.replace(base, piece=pick(s.piece), rot=pick(s.rot), x=pick(s.x), y=pick(s.y),
                                  last_rot=pick(s.last_rot), last_kick=pick(s.last_kick)))
        gained = (locked.lines - c.lines[game]).float()
        lost = topped_out(locked)
        board, ctx = encode_player(locked, net.context)  # Next is still empty here
        k = len(game)
        h = features(net, pad_to(board, padded(k)), fast_dtype(b.device))[:k]
        q7 = []
        for shape in range(SHAPES):
            piece = torch.full_like(game, shape + 1)
            fits = V.can_place(locked.board, piece, torch.zeros_like(piece), on("SPAWN_X", b.device)[piece],
                               on("SPAWN_Y", b.device)[piece])
            ctx[:, :7] = 0
            ctx[:, shape] = 1
            v = net.head(torch.cat([h, ctx], 1)).squeeze(1)
            q7.append(scatter_max(gained + gamma * (~lost & fits).float() * v, game, len(rows)))
        out[rows] = torch.stack(q7, 1)
    rows = empty.nonzero().flatten()
    if len(rows):
        c = b.take(rows.repeat_interleave(SHAPES))
        shapes = torch.arange(SHAPES, device=b.device).repeat(len(rows))
        c = V.deal(c, shapes + 1, torch.ones_like(c.dealt))
        _, aft, q = placement_values(lambda bd, cx, g: values(net, bd, cx), gamma, c, net.context)
        out[rows] = scatter_max(q, aft.game, c.n).view(-1, SHAPES)
    return out


def placement_values(value_fn: Callable, gamma: float, b: V.Batch, context: int = 16):
    """(slots, afterstates, q) with q = lines + gamma * V(afterstate), or just the lines on a top-out."""
    s, aft = V.valid_afterstates(b)
    board, ctx = encode_player(aft.after, context)
    v = value_fn(board, ctx, aft.game)
    q = (aft.after.lines - b.lines[aft.game]).float() + gamma * (~topped_out(aft.after)).float() * v
    return s, aft, q


# ---------------------------------------------------------------------------- dealers

@dataclass
class Turn:
    """What a dealer sees: the games it deals for, their penalty state, and which picks start a penalty."""
    b: V.Batch
    pen: PenaltyRules
    would: torch.Tensor  # (N, 7)
    cap: torch.Tensor | None = None  # (N,) pieces at which the Player wins


def bag_shape(b: V.Batch) -> torch.Tensor:
    return rng.piece_at(b.seed, b.opening, torch.zeros_like(b.seed), b.next_index) - 1


class Bag:
    """The game's own seeded 7-bag. The penalty rule does not apply to it (it never triggers it)."""
    ruled = False

    def __call__(self, t: Turn) -> torch.Tensor:
        return bag_shape(t.b)


class CountedBag(Bag):
    """The 7-bag, but counted: a Player that sees the counts then gets real ones. (A bag never breaks the rule.)"""
    ruled = True


class Uniform:
    ruled = True

    def __init__(self, seed: int = 0):
        self.seed, self.gen = seed, None

    def __call__(self, t: Turn) -> torch.Tensor:
        if self.gen is None:
            self.gen = torch.Generator(device=t.b.device).manual_seed(self.seed)
        return torch.randint(0, SHAPES, (t.b.n,), device=t.b.device, generator=self.gen)


class AlternateSZ:
    ruled = True

    def __call__(self, t: Turn) -> torch.Tensor:
        return 3 + t.pen.total % 2


def avoiding(q: torch.Tensor, would: torch.Tensor) -> torch.Tensor:
    """argmax of q over the picks that start no penalty, or over all of them if every pick would."""
    free = ~would
    return q.masked_fill(would & free.any(1, keepdim=True), float("-inf")).argmax(1)


class Net:
    """A trained Adversary. `avoid` adds the scripted filter: never take a penalty that can be avoided."""
    ruled = True

    def __init__(self, net, avoid: bool = False):
        self.net, self.avoid = net, avoid

    @torch.no_grad()
    def q(self, t: Turn) -> torch.Tensor:
        return values(self.net, *encode_adversary(t.b, t.pen, self.net.context, t.cap))

    def __call__(self, t: Turn) -> torch.Tensor:
        q = self.q(t)
        return avoiding(q, t.would) if self.avoid else q.argmax(1)


class Tilt(Net):
    """An Adversary that only sets the odds: the pick is drawn from softmax(q / t) (see dial.py)."""

    def __init__(self, net, t: float, seed: int = 0):
        super().__init__(net)
        self.t, self.seed, self.gen = t, seed, None

    def __call__(self, t: Turn) -> torch.Tensor:
        if self.gen is None:
            self.gen = torch.Generator(device=t.b.device).manual_seed(self.seed)
        return torch.multinomial(torch.softmax(self.q(t).double() / self.t, 1), 1, generator=self.gen).squeeze(1)


class FairThenAttack(Net):
    """Deals the fair 7-bag for the first `fair` pieces, then attacks like the "avoid" dealer."""

    def __init__(self, net, fair: int = 300):
        super().__init__(net, avoid=True)
        self.fair = fair

    def __call__(self, t: Turn) -> torch.Tensor:
        return torch.where(t.b.pieces < self.fair, bag_shape(t.b), super().__call__(t))


class PlayersWorst:
    """Deals the shape the Player itself values least, without taking avoidable penalties."""
    ruled = True

    def __init__(self, net, gamma: float = 0.99, avoid: bool = True):
        self.net, self.gamma, self.avoid = net, gamma, avoid

    def __call__(self, t: Turn) -> torch.Tensor:
        q = -penalty_values(self.net, self.gamma, t.b)
        return avoiding(q, t.would) if self.avoid else q.argmax(1)


# ---------------------------------------------------------------------------- the arena

@dataclass
class Dealt:
    shape: torch.Tensor       # (N,) shape put in Next (0 in the first turn, where Next was already there)
    first: torch.Tensor       # first turn: nobody picked
    by_player: torch.Tensor   # picked by the Player, during a penalty
    started: torch.Tensor     # this pick started a penalty
    free: torch.Tensor        # a pick without a penalty was available


class Arena:
    """N games. `dealers` and `players` are lists of (count, thing): consecutive blocks of games."""

    def __init__(self, b: V.Batch, penalty: PenaltyConfig, dealers: list, device, cap: int | None = None):
        self.b = V.start_dealt(b)
        self.cap = None if cap is None else torch.full((b.n,), cap, dtype=torch.int64, device=device)
        self.pen = make_rules(b.n, penalty, device)
        self.dealers = dealers
        assert sum(n for n, _ in dealers) == b.n
        self.ruled = torch.cat([torch.full((n,), d.ruled, device=device) for n, d in dealers])

    def deal(self, players_pick: Callable, override: Callable | None = None) -> Dealt:
        """Fill Next in every game. `players_pick(b, rows)` gives the Player's choice for the rows in a
        penalty; `override(turn, shape)` may replace the dealer's picks (exploration)."""
        b, pen = self.b, self.pen
        first = b.pieces == 0
        would = pen.would_trigger()
        parts, lo = [], 0
        for n, dealer in self.dealers:
            cut = slice(lo, lo + n)
            lo += n
            if n:
                parts.append(dealer(Turn(b.map(lambda t: t[cut]), pen.take(cut), would[cut],
                                         None if self.cap is None else self.cap[cut])))
        shape = torch.cat(parts)
        if override is not None:
            shape = override(Turn(b, pen, would, self.cap), shape)
        by_player = (pen.left > 0) & ~first
        rows = by_player.nonzero().flatten()
        if len(rows):
            shape = shape.index_put((rows,), players_pick(b.take(rows), rows))
        self.b = V.deal(b, shape + 1, ~first)
        started = pen.record(shape, ~first & self.ruled)
        return Dealt(torch.where(first, 0, shape), first, by_player, started, (~would).any(1))

    def advance(self, after: V.Batch) -> None:
        self.b = after

    def restart(self, mask: torch.Tensor, seeds: torch.Tensor) -> None:
        self.b = V.reset_rows(self.b, mask, seeds)
        self.pen.reset(mask)

    def keep(self, index: torch.Tensor) -> None:
        """Drop finished games (evaluation; one dealer only)."""
        assert len(self.dealers) == 1
        self.b, self.pen, self.ruled = self.b.take(index), self.pen.take(index), self.ruled[index]
        self.cap = None if self.cap is None else self.cap[index]
        self.dealers = [(len(index), self.dealers[0][1])]


def chosen_row(q: torch.Tensor, s: V.Slots, aft: V.Afterstates, n: int) -> torch.Tensor:
    """Row in `aft` of each game's best placement (the first slot on ties, like the harness)."""
    dense = torch.full((n, V.A), float("-inf"), device=q.device)
    dense[aft.game, aft.slot] = q
    return row_of(dense.argmax(1), s, aft)


def row_of(action: torch.Tensor, s: V.Slots, aft: V.Afterstates) -> torch.Tensor:
    index = torch.full(s.valid.shape, -1, dtype=torch.int64, device=action.device)
    index[aft.game, aft.slot] = torch.arange(len(aft.game), device=action.device)
    return index.gather(1, action.unsqueeze(1)).squeeze(1)
