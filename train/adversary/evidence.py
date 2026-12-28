"""How strong is the evidence that a match's pieces did not come from a random dealer?

    python -m train.adversary.evidence PICKS.pt [...] [--limit PIECES]     (files saved by train.adversary.dial --save)

Matches are cut at the piece limit that gives 50/50 (or --limit). Two measures:

  likelihood ratio  knows the odds the Adversary gave every piece: the sum of log(odds of the piece that came / (1/7)).
                    No test can do better on average. Reported: when it first reaches 100 to 1, and where it stands at the end.
  chi-square        sees only the pieces: the shape counts, the pairs of neighbours, and the pairs one apart. The smallest of the three
                    p-values is compared with that of simulated random matches of the same length; a match is flagged at 1%.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics

import torch

SHAPES, SAMPLES = 7, 20_000


def chi2(x: torch.Tensor) -> torch.Tensor:
    """(M, n) picks to (M, 3) statistics. All windows have the same length, so the sums of squares are enough."""
    out = []
    for cells, k in ((x, SHAPES), (x[:, :-1] * SHAPES + x[:, 1:], SHAPES**2), (x[:, :-2] * SHAPES + x[:, 2:], SHAPES**2)):
        c = torch.zeros(len(x), k, dtype=torch.int64, device=x.device).scatter_add_(1, cells, torch.ones_like(cells)).double()
        e = cells.shape[1] / k
        out.append(((c - e) ** 2 / e).sum(1))
    return torch.stack(out, 1)


class Random:
    """The three statistics of random matches of n pieces, and of their smallest p-value."""

    def __init__(self, n: int, device, seed: int = 0):
        gen = torch.Generator(device=device).manual_seed(seed + n)
        s = torch.cat([chi2(torch.randint(0, SHAPES, (2000, n), generator=gen, device=device)) for _ in range(2 * SAMPLES // 2000)])
        self.base = s[:SAMPLES].sort(0).values
        self.low = self.p(s[SAMPLES:]).amin(1).sort().values

    def p(self, s: torch.Tensor) -> torch.Tensor:
        """p-value of each statistic."""
        above = SAMPLES - torch.searchsorted(self.base.T.contiguous(), s.T.contiguous()).T
        return (above + 1).double() / (SAMPLES + 1)

    def overall(self, s: torch.Tensor) -> torch.Tensor:
        low = self.p(s).amin(1)
        return (torch.searchsorted(self.low, low, right=True) + 1).double() / (SAMPLES + 1)


def report(path: str, limit: int | None, device) -> dict:
    d = torch.load(path)
    limit = min(limit or d["even_at"] or 10**9, d["picks"].shape[1])
    first, end, p, alone = [], [], [], []
    cache: dict[int, Random] = {}
    for picks, ratio in zip(d["picks"], d["ratio"]):
        keep = picks[:limit] >= 0
        x, r = picks[:limit][keep].long(), ratio[:limit][keep].double().cumsum(0)
        if len(x) < 30:
            continue
        hit = (r >= math.log(100)).nonzero()
        first.append(int(hit[0]) + 1 if len(hit) else math.inf)
        end.append(float(r[-1]) / math.log(10))
        n = max(30, len(x) // 25 * 25)     # few distinct lengths, so few simulations
        if n not in cache:
            cache[n] = Random(n, device)
        ref = cache[n]
        s = chi2(x[None, :n].to(device))
        p.append(float(ref.overall(s)))
        alone.append([float(v) for v in ref.p(s)[0]])
    share = lambda v: round(sum(a <= 0.01 for a in v) / len(v), 3)  # noqa: E731
    mid = statistics.median(first)
    return {"file": path, "limit": limit, "matches": len(p), "median_pieces": int(statistics.median(int((q[:limit] >= 0).sum()) for q in d["picks"])),
            "pieces_to_100_to_1": None if math.isinf(mid) else int(mid), "reach_100_to_1": round(sum(not math.isinf(f) for f in first) / len(first), 3),
            "evidence_at_end_log10": round(statistics.median(end), 1), "flagged_at_1pct": share(p),
            "flagged_alone": dict(zip(("counts", "neighbours", "one apart"), (share(c) for c in zip(*alone))))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for path in a.paths:
        print(json.dumps(report(path, a.limit, a.device)), flush=True)


if __name__ == "__main__":
    main()
