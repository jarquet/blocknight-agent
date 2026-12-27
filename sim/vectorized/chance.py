"""How unlikely the recent picks are from a truly random dealer, as one p-value.

A random dealer picks each of the 7 shapes with chance 1/7, every time, with no memory. Over the last `WINDOW`
counted picks (70 unless set otherwise) we measure seven things, each larger the less random the picks look:

  spread   sum of the squared shape counts (the chi-square test: is the mix uneven overall?)
  most     how often the commonest shape came
  fewest   n minus how often the rarest shape came
  sz       how many S and Z came, together
  repeats  how many picks equal the pick before them
  run      how long the current run of one shape is
  wait     how long the longest-missing shape has been missing

Each has its own p-value: the chance that a random dealer scores at least that high. The score is the smallest
of the seven, and the reported p-value is the chance that a random dealer gets a smallest one at
least that small. So looking at seven things does not make the test stricter than it says. Everything is
tabulated for each number of picks n = 1..WINDOW by `build` (scripts/chance_tables.py).

"Unlikely" is all it measures. It does not see the board, so it cannot tell a cruelly timed S from a harmless one.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from .penalty import SHAPES, PenaltyConfig, PenaltyRules, z_of

WINDOW = 70  # default
CEILING = 20_000  # `spread` is cut off here; a random dealer never gets near it
SAMPLES = 10_000_000
CACHE = Path("runs/chance")
FEATURES = ("spread", "most", "fewest", "sz", "repeats", "run", "wait")


class Recent:
    """The last `window` counted picks of N dealers, with what the features need."""

    def __init__(self, n: int, device="cpu", window: int = WINDOW):
        self.window = window
        i64 = dict(dtype=torch.int64, device=device)
        self.hist = torch.full((n, window), -1, **i64)   # ring buffer
        self.total = torch.zeros(n, **i64)
        self.counts = torch.zeros(n, SHAPES, **i64)
        self.repeats = torch.zeros(n, **i64)
        self.last = torch.full((n,), -1, **i64)
        self.run = torch.zeros(n, **i64)
        self.since = torch.zeros(n, SHAPES, **i64)       # picks since each shape last came

    @property
    def n(self) -> torch.Tensor:
        return self.total.clamp(max=self.window)

    def features(self) -> torch.Tensor:
        """(N, 7) int64."""
        c = self.counts
        n = self.n
        return torch.stack([(c * c).sum(1), c.amax(1), n - c.amin(1), c[:, 3] + c[:, 4], self.repeats,
                            torch.minimum(self.run, n), torch.minimum(self.since.amax(1), n)], 1)

    def after(self, shape: torch.Tensor) -> "Recent":
        """The state after one more pick each."""
        out = object.__new__(Recent)
        out.window = self.window
        full = (self.total >= self.window).to(torch.int64)
        at = (self.total % self.window).unsqueeze(1)
        oldest = self.hist.gather(1, at)
        second = self.hist.gather(1, (at + 1) % self.window)
        one = torch.ones_like(at)
        out.counts = self.counts.scatter_add(1, oldest.clamp(min=0), -full.unsqueeze(1)).scatter_add(1, shape.unsqueeze(1), one)
        out.hist = self.hist.scatter(1, at, shape.unsqueeze(1))
        same = (shape == self.last).to(torch.int64)
        out.repeats = self.repeats + same - full * (oldest == second).squeeze(1).to(torch.int64)
        out.run = self.run * same + 1
        out.since = (self.since + 1).scatter(1, shape.unsqueeze(1), 0)
        out.last, out.total = shape, self.total + 1
        return out

    def select(self, mask: torch.Tensor, other: "Recent") -> "Recent":
        """Rows of `other` where mask is set, else of self."""
        out = object.__new__(Recent)
        for k, v in vars(self).items():
            if k == "window":
                out.window = v
                continue
            o = getattr(other, k)
            setattr(out, k, torch.where(mask.view(-1, *[1] * (v.dim() - 1)), o, v))
        return out

    def take(self, index) -> "Recent":
        out = object.__new__(Recent)
        for k, v in vars(self).items():
            setattr(out, k, v if k == "window" else v[index])
        return out


class Tables:
    """log10 of the chances, for every n: `tail[n, k, v]` = P(feature k >= v), and the p-value of a smallest one."""

    def __init__(self, tail: torch.Tensor, grid: torch.Tensor, combined: torch.Tensor):
        self.tail, self.grid, self.combined = tail, grid, combined

    def to(self, device) -> "Tables":
        return Tables(*(t.to(device) for t in (self.tail, self.grid, self.combined)))

    def each(self, r: Recent) -> torch.Tensor:
        """(N, 7): log10 p of each feature (0 before the first pick)."""
        f = r.features().clamp(max=self.tail.shape[2] - 1)
        k = torch.arange(len(FEATURES), device=f.device)
        return self.tail[r.n.unsqueeze(1), k, f]

    def overall(self, r: Recent) -> torch.Tensor:
        """(N,): log10 of the p-value."""
        low = self.each(r).amin(1)
        return self.combined[r.n, bin_of(low, self.grid)]


def bin_of(low: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return torch.searchsorted(grid, low.contiguous() - 1e-9).clamp(max=len(grid) - 1)


def build(samples: int, device, seed: int = 0, batch: int = 500_000, window: int = WINDOW) -> Tables:
    """Simulate random dealers: once for the tails, and again, with other picks, for the smallest of the seven.

    A value never seen gets the chance 1 / samples, so the smallest p-value reported is about that."""
    size = min(window * window, CEILING) + 1
    gen = torch.Generator(device=device).manual_seed(seed)
    rounds = -(-samples // batch)
    samples = rounds * batch
    count = torch.zeros(window + 1, len(FEATURES), size, dtype=torch.int64, device=device)
    ones = torch.ones(batch, dtype=torch.int64, device=device)
    grid = torch.linspace(-9, 0, 9001, device=device, dtype=torch.float64)
    low_count = torch.zeros(window + 1, len(grid), dtype=torch.int64, device=device)
    tail = None
    for phase in range(2):
        for _ in range(rounds):
            r = Recent(batch, device, window)
            for n in range(1, window + 1):
                r = r.after(torch.randint(0, SHAPES, (batch,), generator=gen, device=device))
                if phase == 0:
                    f = r.features().clamp(max=size - 1)
                    for k in range(len(FEATURES)):
                        count[n, k].index_add_(0, f[:, k], ones)
                else:
                    low_count[n].index_add_(0, bin_of(tail[n].gather(1, r.features().clamp(max=size - 1).T).amin(0), grid), ones)
        if phase == 0:
            count[0, :, 0] = samples
            tail = torch.log10(count.flip(2).cumsum(2).flip(2).clamp(min=1).double() / samples)
    low_count[0, -1] = samples
    return Tables(tail, grid, torch.log10(low_count.cumsum(1).clamp(min=1).double() / samples))


@lru_cache(maxsize=4)
def cached(window: int, device: str) -> Tables:
    """The tables for a window, simulated once (about 10 minutes for 280 picks) and kept in runs/chance."""
    path = CACHE / f"tables_{window}.pt"
    if not path.exists():
        t = build(SAMPLES, device, window=window)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save((t.tail.float().cpu(), t.grid.cpu(), t.combined.cpu()), path)
    tail, grid, combined = torch.load(path, map_location=device)
    return Tables(tail.double(), grid, combined)


def make_rules(n: int, cfg: PenaltyConfig, device):
    if cfg.p_limit is None:
        return PenaltyRules(n, cfg, device)
    if cfg.order:
        from . import order
        assert cfg.carry, "the order rule always carries its history between matches"
        return order.OrderRules(n, order.cached(str(device)), cfg.p_limit, cfg.penalty_picks, device)
    return ChanceRules(n, cached(cfg.window, str(device)), cfg.p_limit, cfg.penalty_picks, device, cfg.carry)


class ChanceRules:
    """The penalty rule with one threshold: a pick is penalized if it leaves the p-value below `p_limit` and
    pushed one of the features that put it there further from random (see `pushes`).

    What counts is the pick, not whether the feature changed. In a full window a new S can replace an old S: nothing
    changes, but the picks stay as unlikely as before. An earlier version asked for a change, and an Adversary learned to
    pay once and then deal 90% S and Z for free, across matches.

    The tests can also contradict each other (the rarest shape is not the longest missing), so that every pick pushes one.
    Then the picks that push the fewest are free: there is always a way out without a penalty."""

    def __init__(self, n: int, tables: Tables, p_limit: float, penalty_picks: int, device="cpu", carry: bool = False):
        self.carry, self.size = carry, len(tables.tail) - 1
        self.t, self.log_limit, self.penalty_picks = tables, torch.log10(torch.tensor(p_limit)).item(), penalty_picks
        self.recent = Recent(n, device, len(tables.tail) - 1)
        self.left = torch.zeros(n, dtype=torch.int64, device=device)
        # the largest single-feature log p that already gives an overall p below the limit, for each n
        below = tables.combined < self.log_limit
        self.critical = torch.where(below.any(1), tables.grid[(below.sum(1) - 1).clamp(min=0)], -99.0)

    @staticmethod
    def pushes(before: Recent, shape: torch.Tensor, after: Recent) -> torch.Tensor:
        """(N, 7): does this pick move each feature away from random, compared with a better pick?"""
        s = shape.unsqueeze(1)
        mine = after.counts.gather(1, s).squeeze(1)              # how often this shape came, this pick included
        others = after.counts.scatter_add(1, s, -torch.ones_like(s))  # the counts without this pick
        repeat = shape == before.last
        return torch.stack([(mine - 1) * SHAPES > after.n - 1,    # spread: a shape that is already above average
                            mine == after.counts.amax(1),        # most: it is, or becomes, the commonest
                            mine - 1 > others.amin(1),           # fewest: a rarer shape was there to pick
                            (shape == 3) | (shape == 4), repeat, repeat,
                            before.since.gather(1, s).squeeze(1) < before.since.amax(1)], 1)  # wait: not the longest missing

    def faults(self, before: Recent, shape: torch.Tensor) -> torch.Tensor:
        """(N,): how many tests this pick leaves too unlikely and pushes further."""
        after = before.after(shape)
        far = self.t.each(after) <= self.critical[after.n].unsqueeze(1)
        return (far & self.pushes(before, shape, after)).sum(1)

    def would_trigger(self) -> torch.Tensor:
        n = len(self.left)
        each = []
        for s in range(SHAPES):
            shape = torch.full((n,), s, device=self.left.device)
            each.append(self.faults(self.recent, shape))
        faults = torch.stack(each, 1)
        return (faults > faults.amin(1, keepdim=True)) & (self.left == 0).unsqueeze(1)

    def record(self, shape: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        mask = torch.ones_like(self.left, dtype=torch.bool) if mask is None else mask
        counted = mask & (self.left == 0)
        after = self.recent.after(shape)
        started = counted & self.would_trigger().gather(1, shape.unsqueeze(1)).squeeze(1)
        self.recent = self.recent.select(counted, after)
        self.left = torch.where(started, self.penalty_picks, (self.left - mask.to(torch.int64)).clamp(min=0))
        return started

    # The same interface as PenaltyRules, for the arena and the networks' inputs.
    @property
    def n(self) -> torch.Tensor:
        return self.recent.n

    @property
    def total(self) -> torch.Tensor:
        return self.recent.total

    def overall(self) -> torch.Tensor:
        return self.t.overall(self.recent)

    def z(self) -> torch.Tensor:
        return z_of(self.recent.counts)

    def extra(self) -> torch.Tensor:
        """(N, 28): how close each feature is, which picks would be penalized, the last pick, and the waits."""
        r = self.recent
        last = torch.nn.functional.one_hot(r.last.clamp(min=0), SHAPES) * (r.last >= 0).unsqueeze(1)
        return torch.cat([self.t.each(r) / 4, self.would_trigger(), last, r.since.clamp(max=70) / 35], 1).float()

    def reset(self, mask: torch.Tensor) -> None:
        if not self.carry:
            self.recent = self.recent.select(mask, Recent(len(mask), mask.device, self.recent.window))
            self.left = torch.where(mask, 0, self.left)

    def _with(self, recent: Recent, left: torch.Tensor) -> "ChanceRules":
        out = object.__new__(ChanceRules)
        out.__dict__.update(self.__dict__)
        out.recent, out.left = recent, left
        return out

    def take(self, index) -> "ChanceRules":
        return self._with(self.recent.take(index), self.left[index])

    def join(self, others: list["ChanceRules"]) -> "ChanceRules":
        recent = object.__new__(Recent)
        for k, v in vars(self.recent).items():
            setattr(recent, k, v if k == "window" else torch.cat([getattr(o.recent, k) for o in others]))
        return self._with(recent, torch.cat([o.left for o in others]))
