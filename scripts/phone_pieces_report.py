"""How random are the pieces dealt on the phone? Reads what scripts.phone_pieces recorded.

    python -m scripts.phone_pieces_report runs/phone/pieces.jsonl [--dial 0.0335] [--min 300]

Every figure stands next to the same figure for a random dealer (each piece 1 in 7, independent) that dealt the same matches: its
average and the range that holds 95% of 2,000 simulated repeats. The pooled chi-square adds the counts of all matches; pairs never span two matches.
"""

import argparse
import json
from collections import OrderedDict

import torch

from train.adversary.evidence import Random, chi2

NAMES = "IOTSZJL"
SIMS = 2000


def stretches(path: str, dial: float) -> list[tuple[str, list[int], float]]:
    out: OrderedDict[str, list] = OrderedDict()
    for line in open(path):
        r = json.loads(line)
        if r["dial"] != dial:
            continue
        key = r["session"]
        if key in out and not r["joined"]:
            key += f"#{r['pieces']}"  # a gap: a stretch of its own
        cur = out.setdefault(key, [[], 0.0])
        cur[0] += [int(c) for c in r["new"]]
        cur[1] = r["evidence"]
    return [(k, v[0], v[1]) for k, v in out.items()]


def stats(x: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """(M, 13): x is (M, total) picks, all stretches laid end to end. 7 shares, repeats, two back, few shapes, 3 chi-squares."""
    m = len(x)
    counts = torch.zeros(m, 7, dtype=torch.int64)
    pair = [torch.zeros(m, 49, dtype=torch.int64) for _ in range(2)]
    few, windows, at = torch.zeros(m), 0, 0
    one = torch.nn.functional.one_hot
    for n in lengths:
        s = x[:, at:at + n]
        at += n
        counts += one(s, 7).sum(1)
        for k in (1, 2):
            cells = s[:, :-k] * 7 + s[:, k:]
            pair[k - 1].scatter_add_(1, cells, torch.ones_like(cells))
        c = torch.nn.functional.pad(one(s, 7).cumsum(1), (0, 0, 1, 0))
        few += (((c[:, 14:] - c[:, :-14]) > 0).sum(2) <= 4).sum(1)
        windows += n - 13
    total = counts.sum(1, keepdim=True)
    same = [p[:, ::8].sum(1) / p.sum(1) for p in pair]
    q = [((c - c.sum(1, keepdim=True) / c.shape[1]) ** 2 / (c.sum(1, keepdim=True) / c.shape[1])).sum(1) for c in (counts, *pair)]
    return torch.cat([counts / total, torch.stack([*same, few / windows, *q], 1)], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dial", type=float, default=0.0335)
    ap.add_argument("--min", type=int, default=300, help="shorter stretches are left out of the per-match tests")
    a = ap.parse_args()
    ms = [m for m in stretches(a.path, a.dial) if len(m[1]) >= 14]
    lengths = [len(p) for _, p, _ in ms]
    real = stats(torch.tensor([sum((p for _, p, _ in ms), [])]), lengths)[0]
    gen = torch.Generator().manual_seed(1)
    sims = torch.cat([stats(torch.randint(0, 7, (20, sum(lengths)), generator=gen), lengths) for _ in range(SIMS // 20)])
    print(f"{len(ms)} matches or parts of matches, {sum(lengths)} pieces")
    lo, hi = sims.quantile(0.025, 0), sims.quantile(0.975, 0)
    for i, name in enumerate([*NAMES, "same as the piece before", "same as two before", "14-piece stretches with 4 or fewer shapes"]):
        print(f"{name:>42}: {100 * real[i]:6.2f}%   random {100 * sims[:, i].mean():6.2f}% ({100 * lo[i]:.2f} to {100 * hi[i]:.2f})")
    for i, name in enumerate(["shape counts", "neighbouring pairs", "pairs one apart"]):
        v = 10 + i
        print(f"{'pooled chi-square, ' + name:>42}: {real[v]:7.1f}   random {sims[:, v].mean():6.1f}   p = {(int((sims[:, v] >= real[v]).sum()) + 1) / (SIMS + 1):.4f}")
    flagged = tested = 0
    cache: dict[int, Random] = {}
    print("per match: pieces, chi-square p (counts, neighbours, one apart, overall), log10 of the likelihood ratio at the last save")
    for key, p, ev in ms:
        if len(p) < a.min:
            continue
        n = len(p) // 25 * 25
        ref = cache.setdefault(n, None) or Random(n, "cpu")
        cache[n] = ref
        s = chi2(torch.tensor([p[:n]]))
        overall = float(ref.overall(s))
        tested += 1
        flagged += overall <= 0.01
        print(f"  {key[:8]} {len(p):5d}  " + "  ".join(f"{float(v):.3f}" for v in ref.p(s)[0]) + f"  {overall:.4f}  {ev:6.1f}")
    print(f"flagged at 1%: {flagged} of {tested} matches (a random dealer: {tested / 100:.1f})")


if __name__ == "__main__":
    main()
