"""Calibrate the one-threshold rule, and score real Adversaries on it (docs/decisions/0013-adversary.md).

    python scripts/chance_study.py tables --samples 20000000     # writes runs/chance/tables.pt
    python scripts/chance_study.py random                         # how often a random dealer trips each threshold
    python scripts/chance_study.py score --dealer b5=... --player v1=...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.vectorized import chance as C  # noqa: E402
from sim.vectorized.penalty import SHAPES, PenaltyConfig  # noqa: E402

TABLES = Path("runs/chance/tables.pt")
LIMITS = (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0001)


def load(device) -> C.Tables:
    return C.Tables(*torch.load(TABLES, map_location=device))


def bag_picks(n: int, length: int, gen, device) -> torch.Tensor:
    bags = torch.rand(n, -(-length // 7), 7, generator=gen, device=device).argsort(2).flatten(1)
    return bags[:, :length]


def random_dealers(device, games=20000, length=2000) -> None:
    t, gen = load(device), torch.Generator(device=device).manual_seed(77)
    streams = {"random": torch.randint(0, SHAPES, (games, length), generator=gen, device=device),
               "7-bag": bag_picks(games, length, gen, device)}
    for name, s in streams.items():
        for limit in LIMITS:
            rule = C.ChanceRules(games, t, limit, 3, device)
            trips = torch.stack([rule.record(s[:, i]) for i in range(length)], 1)
            print(json.dumps({"dealer": name, "p_limit": limit, "trips_per_100": round(100 * float(trips.float().mean()), 3),
                              **{f"games_tripped_by_{k}": round(float(trips[:, :k].any(1).float().mean()), 3) for k in (100, 214, 1000)}}), flush=True)
    # what each limit allows once the window is full
    for limit in LIMITS:
        rule = C.ChanceRules(1, t, limit, 3, device)
        crit = rule.critical[C.WINDOW]
        first = {f: int((t.tail[C.WINDOW, k] <= crit).to(torch.int64).argmax()) for k, f in enumerate(C.FEATURES)}
        print(json.dumps({"p_limit": limit, "single_test_level": float(f"{10 ** float(crit):.3g}"), "penalized_from": first,
                          "fewest_allowed": C.WINDOW - first["fewest"] + 1}))


def score(args, device) -> None:
    from train.adversary import game as G, match as M
    from train.adversary.model import load_player
    t, cfg = load(device), PenaltyConfig(args.threshold, args.picks)
    seeds = M.seeds_for("val", args.games)
    for p in args.player:
        pname, path = p.split("=", 1)
        net = load_player(path, device)
        for spec in args.dealer:
            name, dealer = M.make_dealer(spec, net, device)
            picks = [[] for _ in seeds]
            row = list(range(len(seeds)))
            deal, keep = G.Arena.deal, G.Arena.keep

            def spy_deal(self, *a, **k):
                d = deal(self, *a, **k)
                for g, s, mine in zip(row, d.shape.tolist(), (~d.first & ~d.by_player).tolist()):
                    if mine:
                        picks[g].append(s)
                return d

            def spy_keep(self, index):
                row[:] = [row[i] for i in index.tolist()]
                return keep(self, index)

            G.Arena.deal, G.Arena.keep = spy_deal, spy_keep
            try:
                r = M.play(net, dealer, seeds, args.cap, cfg, device)
            finally:
                G.Arena.deal, G.Arena.keep = deal, keep
            n, length = len(seeds), max(map(len, picks))
            s = torch.tensor([q + [0] * (length - len(q)) for q in picks], device=device)
            real = torch.tensor([[i < len(q) for i in range(length)] for q in picks], device=device)
            rec, low, feats, raw = C.Recent(n, device), [], [], []
            for i in range(length):
                rec = rec.after(s[:, i])
                raw.append(rec.features())
                low.append(t.overall(rec))
                feats.append(t.each(rec))
            low, feats, raw = (torch.stack(x, 1) for x in (low, feats, raw))
            full = real & (torch.arange(length, device=device) >= C.WINDOW - 1)
            at = low[full]
            worst = low.masked_fill(~real, 0).amin(1)
            q = lambda x: float(f"{10 ** float(x):.2g}")  # noqa: E731
            print(json.dumps({
                "player": pname, "dealer": name, "median_pieces": sorted(r["pieces"])[n // 2],
                "median_p_full_window": q(at.median()), "median_over_games_of_lowest_p": q(worst.median()),
                "share_of_picks_below": {str(k): round(float((at < torch.log10(torch.tensor(k))).float().mean()), 3) for k in LIMITS},
                "median_features": dict(zip(C.FEATURES, raw[full].double().median(0).values.tolist())),
                "median_p_by_feature": {f: q(feats[full][:, k].median()) for k, f in enumerate(C.FEATURES)},
                "first_pick_below_0.001": sorted(int(x) for x in torch.where((low < -3) & real, torch.arange(1, length + 1, device=device), 9999).amin(1).tolist())[n // 2],
            }), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("tables", "random", "score"))
    ap.add_argument("--samples", type=int, default=20_000_000)
    ap.add_argument("--dealer", action="append", default=[])
    ap.add_argument("--player", action="append", default=[])
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--picks", type=int, default=3)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.what == "tables":
        t = C.build(args.samples, device)
        TABLES.parent.mkdir(parents=True, exist_ok=True)
        torch.save((t.tail, t.grid, t.combined), TABLES)
    elif args.what == "random":
        random_dealers(device)
    else:
        score(args, device)


if __name__ == "__main__":
    main()
