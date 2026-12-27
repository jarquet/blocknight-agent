"""The stricter chance rule: are the recent picks unlikely from a truly random dealer, in their mix or their order?

chance.py looks at seven things in the last 280 picks and misses the order: within its limits an Adversary could
alternate two or three shapes for a while. This rule keeps those seven and adds more tests, all under one threshold:

  spread   how uneven the mix is, in the last 14, 30, 100, 280 and 1,000 picks (and, in 280, whether it is too even)
  same     how many picks equal the one k before (k = 1..7), in the last 30, 100 and 280 (and, in 280, whether too few do)
  pairs    how uneven the mix of (pick, next pick) is in the last 280 and 1,000, and of (pick, the one after next) in 280
  sum      all of the above together: the sum of their -log10 p. It catches a dealer that leans a little on every test

Each has its own p-value, tabulated from simulated random dealers. The overall p-value is the chance that a random
dealer's smallest one is at least that small, so more tests do not make the threshold stricter than it says.

A pick is penalized if it leaves any test past the limit, unless no other pick does better: `excess` adds up how far past the limit
each test is, and only the picks with the least excess are free. So past the limit the only free picks are the ones
that lead back fastest, and there is always one. (chance.py let a dealer stay past the limit for free.)

The history starts as 1,000 random picks and is always carried between matches, so every window is always full.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import torch

from .penalty import SHAPES, z_of

LONG = 1000
WINDOWS = (14, 30, 100, 280, LONG)
SIZE = 20_001        # values per test; a random dealer never gets near the end
CACHE = Path("runs/chance/order_tables.pt")

# The first seven are chance.py's, in its order. "low" tests are for picks that look too regular.
TESTS: tuple[tuple, ...] = (
    ("spread", 280), ("most", 280), ("fewest", 280), ("sz", 280), ("same", 280, 1), ("run",), ("wait",),
    ("spread", 14), ("spread", 30), ("spread", 100), ("spread", LONG), ("even", 280),
    *(("same", 280, k) for k in range(2, 8)), *(("same", 100, k) for k in range(1, 8)), *(("same", 30, k) for k in range(1, 5)),
    ("differ", 280, 1), ("differ", 280, 2),
    ("pairs", 280, 1), ("pairs", LONG, 1), ("pairs", 280, 2),
)
T = len(TESTS)
SAMES = [(w, k) for w in (30, 100, 280) for k in range(1, 8)]
PAIRS = [(280, 1), (LONG, 1), (280, 2)]


class History:
    """The last 1,000 counted picks of N dealers, and the running sums the tests need."""

    def __init__(self, picks: torch.Tensor):
        """`picks` (N, 1000), oldest first."""
        n, dev = len(picks), picks.device
        assert picks.shape[1] == LONG
        self.hist, self.pos = picks.to(torch.int8), torch.zeros(n, dtype=torch.int64, device=dev)  # ring: pos = the oldest
        p = picks.long()
        self.counts = torch.stack([torch.nn.functional.one_hot(p[:, -w:], SHAPES).sum(1) for w in WINDOWS], 1)       # (N, 5, 7)
        self.same = torch.stack([(p[:, LONG - w + k:] == p[:, LONG - w:LONG - k]).sum(1) for w, k in SAMES], 1)     # (N, 21)
        self.pairs = torch.stack([torch.nn.functional.one_hot(p[:, LONG - w:LONG - k] * SHAPES + p[:, LONG - w + k:], SHAPES**2).sum(1)
                                  for w, k in PAIRS], 1)                                                               # (N, 3, 49)
        back = p.flip(1)
        hit = torch.nn.functional.one_hot(back, SHAPES).bool()
        self.since = torch.where(hit.any(1), hit.int().argmax(1), LONG)
        differs = back != back[:, :1]
        self.run = torch.where(differs.any(1), differs.int().argmax(1), LONG)

    def ago(self, k: torch.Tensor) -> torch.Tensor:
        """(N, len(k)): the picks k ago (1 = the last one)."""
        return self.hist.gather(1, (self.pos.unsqueeze(1) - k) % LONG).long()

    def picks(self) -> torch.Tensor:
        return self.ago(torch.arange(LONG, 0, -1, device=self.pos.device))

    def options(self) -> torch.Tensor:
        """(N, 7, T): every test's value after each possible pick; larger = less random."""
        dev = self.pos.device
        at = lambda *k: torch.tensor(k, device=dev)  # noqa: E731
        eye = torch.eye(SHAPES, dtype=torch.int64, device=dev)
        n = len(self.pos)
        # the mix of each window, once its oldest pick is gone and s is in
        kept = self.counts.scatter_add(2, self.ago(at(*WINDOWS)).unsqueeze(2), -torch.ones(n, len(WINDOWS), 1, dtype=torch.int64, device=dev))
        mix = kept.unsqueeze(1) + eye.view(1, SHAPES, 1, SHAPES)                                                      # (N, 7, 5, 7)
        sq = (mix * mix).sum(3)
        w280 = mix[:, :, 3]
        w, k = at(*(w for w, _ in SAMES)), at(*(k for _, k in SAMES))
        same = (self.same - (self.ago(w) == self.ago(w - k)).long()).unsqueeze(1) + (self.ago(k).unsqueeze(1) == eye.argmax(1).view(1, -1, 1)).long()
        w, k = at(*(w for w, _ in PAIRS)), at(*(k for _, k in PAIRS))
        gone = self.ago(w) * SHAPES + self.ago(w - k)
        left = self.pairs.scatter_add(2, gone.unsqueeze(2), -torch.ones(n, len(PAIRS), 1, dtype=torch.int64, device=dev))
        new = self.ago(k).unsqueeze(2) * SHAPES + torch.arange(SHAPES, device=dev)                                    # (N, 3, 7)
        psq = ((left * left).sum(2, keepdim=True) + 2 * left.gather(2, new) + 1).transpose(1, 2)                       # (N, 7, 3)
        last = self.ago(at(1))
        run = torch.where(last == torch.arange(SHAPES, device=dev), self.run.unsqueeze(1) + 1, 1).clamp(max=LONG)
        wait = ((self.since + 1).unsqueeze(1) * (1 - eye)).amax(2).clamp(max=LONG)
        out = []
        for t in TESTS:
            match t:
                case ("spread", w): out.append(sq[:, :, WINDOWS.index(w)] - w * w // SHAPES)
                case ("even", w): out.append(w * w // SHAPES + 2000 - sq[:, :, WINDOWS.index(w)])
                case ("most", _): out.append(w280.amax(2))
                case ("fewest", w): out.append(w - w280.amin(2))
                case ("sz", _): out.append(w280[:, :, 3] + w280[:, :, 4])
                case ("same", w, k): out.append(same[:, :, SAMES.index((w, k))])
                case ("differ", w, k): out.append(w - k - same[:, :, SAMES.index((w, k))])
                case ("pairs", w, k): out.append(psq[:, :, PAIRS.index((w, k))] - (w - k) ** 2 // SHAPES**2)
                case ("run",): out.append(run)
                case ("wait",): out.append(wait)
        return torch.stack(out, 2).clamp(0, SIZE - 1)

    def after(self, s: torch.Tensor) -> "History":
        dev = s.device
        at = lambda *k: torch.tensor(k, device=dev)  # noqa: E731
        n, u = len(s), s.unsqueeze(1)
        minus = lambda m: -torch.ones(n, m, 1, dtype=torch.int64, device=dev)  # noqa: E731
        out = object.__new__(History)
        out.counts = (self.counts.scatter_add(2, self.ago(at(*WINDOWS)).unsqueeze(2), minus(len(WINDOWS)))
                      .scatter_add(2, u.unsqueeze(2).expand(-1, len(WINDOWS), 1), -minus(len(WINDOWS))))
        w, k = at(*(w for w, _ in SAMES)), at(*(k for _, k in SAMES))
        out.same = self.same - (self.ago(w) == self.ago(w - k)).long() + (self.ago(k) == u).long()
        w, k = at(*(w for w, _ in PAIRS)), at(*(k for _, k in PAIRS))
        out.pairs = (self.pairs.scatter_add(2, (self.ago(w) * SHAPES + self.ago(w - k)).unsqueeze(2), minus(len(PAIRS)))
                     .scatter_add(2, (self.ago(k) * SHAPES + u).unsqueeze(2), -minus(len(PAIRS))))
        out.run = torch.where(self.ago(at(1)).squeeze(1) == s, self.run + 1, 1)
        out.since = (self.since + 1).scatter(1, u, 0)
        out.hist = self.hist.scatter(1, self.pos.unsqueeze(1), u.to(torch.int8))
        out.pos = (self.pos + 1) % LONG
        return out

    def map(self, fn, *others) -> "History":
        out = object.__new__(History)
        for k, v in vars(self).items():
            setattr(out, k, fn(v, *(getattr(o, k) for o in others)))
        return out


class Tables:
    """log10 chances of a random dealer: `tail[t, v]` = P(test t >= v), `total[i]` = P(sum >= i / 100), and
    `combined[i]` = P(the smallest of all is <= grid[i])."""

    def __init__(self, tail, total, grid, combined):
        self.tail, self.total, self.grid, self.combined = tail, total, grid, combined

    def tests(self, v: torch.Tensor) -> torch.Tensor:
        """(..., T) values to (..., T + 1) log10 p, the sum last."""
        p = self.tail[torch.arange(T, device=v.device), v]
        s = (-p.sum(-1, keepdim=True) * 100).long().clamp(0, len(self.total) - 1)
        return torch.cat([p, self.total[s]], -1)

    def limit(self, p: float) -> float:
        """The largest single log10 p that already means an overall p-value of at most `p`."""
        i = int((self.combined <= math.log10(p)).sum()) - 1
        assert i >= 0, "a threshold below what the tables can tell"
        return float(self.grid[i])

    def overall(self, logs: torch.Tensor) -> torch.Tensor:
        return self.combined[torch.searchsorted(self.grid, logs.amin(-1).contiguous()).clamp(max=len(self.grid) - 1)]


def tail_of(count: torch.Tensor) -> torch.Tensor:
    """log10 P(value >= v) from counts. Past the values seen 100 times it goes on in a straight line, so that a worse
    value always counts as less likely, also where the simulation has nothing to say."""
    seen = count.flip(-1).cumsum(-1).flip(-1).double()
    out = torch.log10(seen.clamp(min=1) / seen[..., :1])
    v = torch.arange(out.shape[-1], device=out.device)
    for row, s in zip(out.view(-1, out.shape[-1]), seen.view(-1, out.shape[-1])):
        end = int((s >= 100).sum()) - 1                                   # the last well-measured value
        start = int((s >= max(100.0, float(s[0]) * 1e-3)).sum()) - 1
        slope = (row[end] - row[start]) / (end - start) if end > start and row[end] < row[start] else torch.tensor(-1.0)
        row[end + 1:] = row[end] + slope * (v[end + 1:] - end)
    return out


def build(samples: int, device, seed: int = 0, batch: int = 50_000, every: int = 10) -> Tables:
    """Three rounds of simulated random dealers: the tests, their sum, and the smallest of all."""
    gen = torch.Generator(device=device).manual_seed(seed)
    grid = torch.linspace(-12, 0, 12_001, device=device, dtype=torch.float64)
    ones = torch.ones(batch, dtype=torch.int64, device=device)
    count = torch.zeros(T, SIZE, dtype=torch.int64, device=device)
    sums = torch.zeros(20_000, dtype=torch.int64, device=device)
    low = torch.zeros(len(grid), dtype=torch.int64, device=device)
    t = Tables(None, torch.zeros(20_000, dtype=torch.float64, device=device), grid, None)
    pick = lambda *s: torch.randint(0, SHAPES, s, generator=gen, device=device)  # noqa: E731
    for phase in range(3):
        h = History(pick(batch, LONG))
        for i in range(every * -(-samples // batch)):
            s = pick(batch)
            if i % every == 0:
                v = h.options()[torch.arange(batch, device=device), s]
                if phase == 0:
                    for j in range(T):
                        count[j].index_add_(0, v[:, j], ones)
                elif phase == 1:
                    sums.index_add_(0, (-t.tests(v)[:, :T].sum(1) * 100).long().clamp(0, len(sums) - 1), ones)
                else:
                    low.index_add_(0, torch.searchsorted(grid, t.tests(v).amin(1).contiguous()).clamp(max=len(grid) - 1), ones)
            h = h.after(s)
        if phase == 0:
            t.tail = tail_of(count)
        elif phase == 1:
            t.total = tail_of(sums)
    t.combined = torch.log10(low.cumsum(0).clamp(min=1).double() / low.sum())
    return t


@lru_cache(maxsize=2)
def cached(device: str) -> Tables:
    if not CACHE.exists():
        t = build(10_000_000, device)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save([x.cpu() for x in (t.tail, t.total, t.grid, t.combined)], CACHE)
    return Tables(*(x.to(device) for x in torch.load(CACHE, map_location=device)))


class OrderRules:
    """Mutable state for N games, with the interface of penalty.PenaltyRules. The first 28 inputs of `extra` are those of
    chance.ChanceRules, so its Adversaries can play here; `more` has the rest."""

    size = 280  # scale of `n` as a network input
    MORE = T + 1 - 7 + SHAPES + 3 * SHAPES

    def __init__(self, n: int, tables: Tables, p_limit: float, penalty_picks: int, device="cpu", seed: int = 0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.t, self.critical, self.penalty_picks = tables, tables.limit(p_limit), penalty_picks
        self.left = torch.zeros(n, dtype=torch.int64, device=device)
        self.total = torch.zeros(n, dtype=torch.int64, device=device)
        self.past = History(torch.randint(0, SHAPES, (n, LONG), generator=gen, device=device))
        self.logs = torch.zeros(n, T + 1, dtype=torch.float64, device=device)  # after the last pick (0: not known yet)
        self._options = None

    def options(self) -> torch.Tensor:
        """(N, 7, T + 1) log10 p of each test after each pick."""
        if self._options is None:
            self._options = self.t.tests(self.past.options())
        return self._options

    def excess(self) -> torch.Tensor:
        """(N, 7): how far past the limit each pick would leave the tests, in log10 p, added up."""
        return (self.critical - self.options()).clamp(min=0).sum(2)

    def would_trigger(self) -> torch.Tensor:
        e = self.excess()
        return (e > e.amin(1, keepdim=True) + 1e-9) & (self.left == 0).unsqueeze(1)

    def record(self, shape: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        mask = torch.ones_like(self.left, dtype=torch.bool) if mask is None else mask
        counted = mask & (self.left == 0)
        started = counted & self.would_trigger().gather(1, shape.unsqueeze(1)).squeeze(1)
        now = self.options()[torch.arange(len(shape), device=shape.device), shape]
        self.logs = torch.where(counted.unsqueeze(1), now, self.logs)
        pick = lambda old, new: torch.where(counted.view(-1, *[1] * (old.dim() - 1)), new, old)  # noqa: E731
        self.past = self.past.map(pick, self.past.after(shape))
        self.total = self.total + counted
        self.left = torch.where(started, self.penalty_picks, (self.left - mask.to(torch.int64)).clamp(min=0))
        self._options = None
        return started

    def overall(self) -> torch.Tensor:
        """(N,): log10 of the overall p-value of the picks so far."""
        return self.t.overall(self.logs)

    @property
    def n(self) -> torch.Tensor:
        return torch.full_like(self.left, self.size)

    def z(self) -> torch.Tensor:
        return z_of(self.past.counts[:, 3])

    def extra(self) -> torch.Tensor:
        """(N, 28), as ChanceRules.extra: seven tests, which picks would be penalized, the last pick, and the waits."""
        last = torch.nn.functional.one_hot(self.past.ago(torch.tensor([1], device=self.left.device)).squeeze(1), SHAPES)
        return torch.cat([self.logs[:, :7] / 4, self.would_trigger(), last, self.past.since.clamp(max=70) / 35], 1).float()

    def more(self) -> torch.Tensor:
        """(N, MORE): the other tests, how close each pick comes to the limit (1 = at it), and the picks 2 to 4 ago."""
        close = (self.options().amin(2) / self.critical).clamp(max=2)
        ago = torch.nn.functional.one_hot(self.past.ago(torch.tensor([2, 3, 4], device=self.left.device)), SHAPES).flatten(1)
        return torch.cat([self.logs[:, 7:] / 4, close, ago], 1).float()

    def reset(self, mask: torch.Tensor) -> None:
        """The history goes on into the next match."""

    def _with(self, fn, *others: "OrderRules") -> "OrderRules":
        out = object.__new__(OrderRules)
        out.__dict__.update(self.__dict__)
        out._options = None
        for k in ("left", "total", "logs"):
            setattr(out, k, fn(getattr(self, k), *(getattr(o, k) for o in others)))
        out.past = self.past.map(fn, *(o.past for o in others))
        return out

    def take(self, index) -> "OrderRules":
        out = self._with(lambda v: v[index])
        if self._options is not None:
            out._options = self._options[index]
        return out

    def join(self, others: list["OrderRules"]) -> "OrderRules":
        return others[0]._with(lambda *v: torch.cat(v), *others[1:])
