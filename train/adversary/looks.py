"""How do the Adversary's pieces differ from a truly random dealer's?

    python -m train.adversary.looks record --player CKPT --adversary CKPT --out picks.pt   (GPU: plays matches)
    python -m train.adversary.looks report picks.pt                                        (compares them)

`record` keeps every pick of validation matches, and how good the dealt shape was for the Player: 0 if it was the best
of the seven Next pieces, 6 if the worst. `report` measures the picks in windows of several lengths, and says how
often each measure is past the value that a random dealer passes at most once in 200 windows (0.5%).
"""

from __future__ import annotations

import argparse
import json

import torch

from .match import SHAPE_NAMES, seeds_for, series

LIMIT = 0.005


class Mixed:
    """`dealer` chooses only a share of the pieces; the others are truly random."""

    def __init__(self, dealer, share: float, device):
        self.dealer, self.share, self.ruled = dealer, share, dealer.ruled
        self.gen = torch.Generator(device=device).manual_seed(0)

    def __call__(self, turn):
        s = self.dealer(turn)
        own = torch.rand(s.shape, generator=self.gen, device=s.device) < self.share
        return torch.where(own, s, torch.randint(0, 7, s.shape, generator=self.gen, device=s.device))


def record(args) -> None:
    from sim.vectorized.penalty import PenaltyConfig

    from . import game as G, win as W
    from .model import load_adversary, load_player
    net, foe = load_player(args.player, args.device), load_adversary(args.adversary, args.device)
    picks = torch.full((args.games, args.cap), -1, dtype=torch.int8)
    rank = picks.clone()
    turn = 0

    def watch(row, before, d):
        nonlocal turn
        b, pen = before
        v = W.penalty_values(net, b, pen, args.cap)
        mine = v.gather(1, d.shape.unsqueeze(1))
        # ties count half, so that a random dealer averages 3
        better = (v > mine).sum(1) + ((v == mine).sum(1) - 1) // 2
        ok = ~d.first
        picks[row.cpu(), turn] = torch.where(ok, d.shape, -1).to(torch.int8).cpu()
        rank[row.cpu(), turn] = torch.where(ok, better, -1).to(torch.int8).cpu()
        turn += 1

    cfg = PenaltyConfig(3.0, 3, 280, "worsening", p_limit=args.p_limit, carry=True)
    dealer = G.Net(foe, avoid=True)
    if args.share < 1:
        dealer = Mixed(dealer, args.share, args.device)
    r = series(net, dealer, seeds_for("val", args.skip + args.games)[args.skip:], args.cap, cfg, args.device, watch=watch)
    torch.save({"picks": picks, "rank": rank, "capped": r["capped"], "pieces": r["pieces"]}, args.out)
    print(json.dumps({"games": args.games, "capped": sum(r["capped"])}))


def measures(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """(M, n) picks to one number per row and measure; larger = less random."""
    m, n = x.shape
    c = torch.nn.functional.one_hot(x, 7).sum(1)
    top = c.sort(1, descending=True).values
    pairs = torch.zeros(m, 49, dtype=torch.int64, device=x.device).scatter_add(1, x[:, :-1] * 7 + x[:, 1:], torch.ones_like(x[:, 1:]))
    out = {"spread": (c * c).sum(1), "commonest": top[:, 0], "top 2 shapes": top[:, :2].sum(1), "top 3 shapes": top[:, :3].sum(1),
           "missing shapes": (c == 0).sum(1), "S and Z": c[:, 3] + c[:, 4], "few I": n - c[:, 0], "pairs": (pairs * pairs).sum(1)}
    for k in (1, 2, 3, 4):
        out[f"same as {k} before"] = (x[:, k:] == x[:, :-k]).sum(1)
    near = torch.zeros_like(x, dtype=torch.bool)
    for k in (1, 2, 3):
        near[:, 3:] |= x[:, 3:] == x[:, 3 - k:n - k]
    out["seen in the last 3"] = near.sum(1)
    return out


def report(path: str, device: str) -> None:
    d = torch.load(path)
    games = [p[p >= 0].long() for p in d["picks"]]
    print(f"{len(games)} matches, {sum(map(len, games))} picks, Player won {sum(d['capped'])}")
    full = torch.stack([g[:999] for g, c in zip(games, d["capped"]) if c and len(g) >= 999] or [games[0]])
    allp = torch.cat(games)
    print("shares", {s: round(float((allp == i).float().mean()), 3) for i, s in enumerate(SHAPE_NAMES)})
    z = (torch.nn.functional.one_hot(full, 7).sum(1) - 999 / 7) / (999 * 6 / 49) ** 0.5
    print("whole matches, mean z of each shape", {s: round(float(z[:, i].mean()), 1) for i, s in enumerate(SHAPE_NAMES)})
    follow = torch.zeros(7, 7)
    for g in games:
        follow.index_put_((g[:-1], g[1:]), torch.ones(len(g) - 1), accumulate=True)
    print("which shape follows which (rows: before; random 0.14)")
    for i, s in enumerate(SHAPE_NAMES):
        print("  ", s, " ".join(f"{v:.2f}" for v in (follow[i] / follow[i].sum()).tolist()))
    print("chance that a pick equals the one k before (random 0.143):",
          {k: round(float(torch.cat([(g[k:] == g[:-k]).float() for g in games]).mean()), 3) for k in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100)})
    r = torch.cat([q[q >= 0] for q in d["rank"]])
    print("how good the dealt piece was for the Player, best to worst (random 0.143 each):",
          [round(float((r == i).float().mean()), 3) for i in range(7)])
    from sim.vectorized.chance import Recent, cached
    t = cached(280, device)
    under, total = 0, 0
    for g in full[:, None].to(device):
        q = Recent(1, device, 280)
        for i, s in enumerate(g[0]):
            q = q.after(s.view(1))
            if i >= 280:
                under, total = under + int(t.overall(q)[0] < torch.log10(torch.tensor(LIMIT))), total + 1
    print(f"the rule's own p-value is under 0.5% after {100 * under / max(1, total):.0f}% of the picks (full windows)")
    gen = torch.Generator(device=device).manual_seed(0)
    for n in (10, 14, 20, 30, 50, 100, 280, 999):
        w = [g[i:i + n] for g in games for i in range(0, len(g) - n + 1, max(1, n // 2))]
        if not w:
            continue
        got = measures(torch.stack(w).to(device))
        parts = [measures(torch.randint(0, 7, (50_000, n), generator=gen, device=device)) for _ in range(20 if n < 999 else 6)]
        row = {}
        for k in got:
            base = torch.cat([p[k] for p in parts]).sort().values
            crit = base[int(len(base) * (1 - LIMIT))]              # P(random > crit) <= 0.5%
            row[k] = (round(100 * float((got[k] > crit).float().mean()), 1), round(float(got[k].float().mean()), 1), round(float(base.float().mean()), 1))
        print(f"windows of {n} ({len(w)}): % past the random 0.5% point (mean, random mean)")
        for k, v in sorted(row.items(), key=lambda t: -t[1][0]):
            print(f"   {k:20} {v[0]:5}%   {v[1]:7} {v[2]:7}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("record")
    a.add_argument("--player", required=True)
    a.add_argument("--adversary", required=True)
    a.add_argument("--games", type=int, default=100)
    a.add_argument("--skip", type=int, default=0)
    a.add_argument("--cap", type=int, default=1000)
    a.add_argument("--p-limit", type=float, default=0.005)
    a.add_argument("--share", type=float, default=1.0, help="the part of the pieces the Adversary chooses; the rest is random")
    a.add_argument("--out", required=True)
    b = sub.add_parser("report")
    b.add_argument("path")
    for p in (a, b):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    record(args) if args.do == "record" else report(args.path, args.device)


if __name__ == "__main__":
    main()
