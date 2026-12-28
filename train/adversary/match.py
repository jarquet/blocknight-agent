"""Play Players against dealers on fixed seeds and report what BLOCKNIGHT_ADVERSARY.md section 6 asks for.

    python -m train.adversary.match --player v1=train/value_rl/checkpoints/v1.pt \
        --dealer bag --dealer sz --dealer a1=runs/adversary_c/best.pt --dealer avoid:a0=... --out out.json

Dealers: bag, uniform, sz, worst (the shape the Player values least), NAME=CKPT (a trained Adversary),
avoid:NAME=CKPT (that network, never taking an avoidable penalty) and fair:NAME=CKPT (7-bag for 300 pieces,
then avoid). `--seeds val` (default) plays the validation seeds, `--seeds eval` the held-out ones.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from eval.harness import EVAL_SEED_BASE, eval_seeds, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import SHAPES, PenaltyConfig

from . import game as G, win as W
from .model import load_adversary, load_player

GAMMA = 0.99
SHAPE_NAMES = "IOTSZJL"
# Held-out seeds for final Adversary results, and validation seeds for choosing checkpoints. Both are apart
# from each other and from the 100 standard evaluation seeds of ADR 0003. Training seeds are random.
HELD_OUT_BASE = EVAL_SEED_BASE + 1_000_000
VALIDATION_BASE = EVAL_SEED_BASE + 2_000_000


def seeds_for(kind: str, n: int) -> list[int]:
    return eval_seeds(n, {"eval": HELD_OUT_BASE, "val": VALIDATION_BASE}[kind])


@torch.no_grad()
def play(net, dealer, seeds: list[int], cap: int, penalty: PenaltyConfig, device="cuda",
         random_penalty_picks: bool = False, noise_seed: int = 0, pen=None, watch=None) -> dict[str, list]:
    """One game per seed. Returns per-game lists. `pen` is the dealers' history from earlier games, see `series`.
    `watch(row, before, dealt)`, if given, sees every turn: the games' numbers, the arena before the deal, and the deal."""
    n = len(seeds)
    arena = G.Arena(V.reset(zen_rules(seeds), device), penalty, [(n, dealer)], device, cap)
    arena.pen = arena.pen if pen is None else pen
    left_over = []
    gen = torch.Generator(device=device).manual_seed(noise_seed)
    i64 = dict(dtype=torch.int64, device=device)
    names = ("pieces", "lines", "capped", "penalties", "avoidable", "adversary_picks", "player_picks",
             "run", "longest_run", "wait_i", "longest_wait_i", "last")
    st = {k: torch.zeros(n, **i64) for k in names}
    st["last"] -= 1
    mix_a, mix_p = torch.zeros(n, SHAPES, **i64), torch.zeros(n, SHAPES, **i64)
    row = torch.arange(n, device=device)

    def players_pick(b, rows):
        if random_penalty_picks:
            return torch.randint(0, SHAPES, (b.n,), device=device, generator=gen)
        if W.wins(net):
            return W.penalty_values(net, b, arena.pen.take(rows), cap).argmax(1)
        return G.penalty_values(net, GAMMA, b).argmax(1)

    for p in range(cap):
        if p % 10_000 == 0 and p:
            print(f"# {p} pieces: {len(row)} of {n} games still going", flush=True)
        before = (arena.b, arena.pen.take(slice(None))) if watch else None
        d = arena.deal(players_pick)
        if watch:
            watch(row, before, d)
        picked = ~d.first
        adv = picked & ~d.by_player
        st["penalties"][row] += d.started
        st["avoidable"][row] += d.started & d.free
        st["adversary_picks"][row] += adv
        st["player_picks"][row] += d.by_player
        mix_a[row, d.shape] += adv
        mix_p[row, d.shape] += d.by_player
        run = torch.where(d.shape == st["last"][row], st["run"][row] + 1, 1) * picked
        st["run"][row] = run
        st["last"][row] = torch.where(picked, d.shape, -1)
        st["longest_run"][row] = torch.maximum(st["longest_run"][row], run)
        wait = torch.where(d.shape == 0, 0, st["wait_i"][row] + 1) * picked
        st["wait_i"][row] = wait
        st["longest_wait_i"][row] = torch.maximum(st["longest_wait_i"][row], wait)

        b = arena.b
        if W.wins(net):
            s, aft, q, _, _ = W.placements(net, b, arena.pen, cap)
        else:
            s, aft, q = G.placement_values(lambda bd, cx, g: G.values(net, bd, cx), GAMMA, b, net.context)
        b = aft.after.take(G.chosen_row(q, s, aft, b.n))
        arena.advance(b)
        ended = G.topped_out(b)
        if p == cap - 1:
            st["capped"][row[~ended]] = 1
            ended = torch.ones_like(ended)
        if bool(ended.any()):
            st["pieces"][row[ended]] = b.pieces[ended]
            st["lines"][row[ended]] = b.lines[ended]
            if penalty.carry:
                left_over.append((row[ended], arena.pen.take(ended)))
            keep = (~ended).nonzero().flatten()
            if len(keep) == 0:
                break
            arena.keep(keep)
            row = row[keep]
    out = {k: st[k].tolist() for k in names if k not in ("run", "wait_i", "last")}
    out["mix_adversary"], out["mix_penalty"] = mix_a.tolist(), mix_p.tolist()
    if left_over:
        order = torch.cat([r for r, _ in left_over]).argsort()
        out["pen"] = arena.pen.join([p for _, p in left_over]).take(order)
    return out


def series(net, dealer, seeds: list[int], cap: int, penalty: PenaltyConfig, device="cuda", warm: int = 2, watch=None, **kw) -> dict[str, list]:
    """`play`, but where the history is carried into the next match, each seed's game comes after `warm` others.

    The earlier games are not counted. Their seeds are the counted game's plus a large offset, never used elsewhere."""
    pen = None
    for i in range(warm if penalty.carry else 0):
        pen = play(net, dealer, [s + (i + 1) * 10**12 for s in seeds], cap, penalty, device, pen=pen, **kw)["pen"]
    return play(net, dealer, seeds, cap, penalty, device, pen=pen, watch=watch, **kw)


def summarize(r: dict[str, list], cap: int) -> dict:
    pieces, total = r["pieces"], sum(r["pieces"])
    adv, ply = sum(r["adversary_picks"]), sum(r["player_picks"])
    share = lambda rows: ({s: round(sum(g[i] for g in rows) / max(1, sum(map(sum, rows))), 3)  # noqa: E731
                           for i, s in enumerate(SHAPE_NAMES)} if sum(map(sum, rows)) else None)
    return {
        "games": len(pieces), "cap": cap, "capped": sum(r["capped"]),
        "median_pieces": statistics.median(pieces), "min_pieces": min(pieces), "max_pieces": max(pieces),
        "mean_pieces": round(statistics.fmean(pieces), 1),
        "median_lines": statistics.median(r["lines"]), "mean_lines": round(statistics.fmean(r["lines"]), 1),
        "penalties": sum(r["penalties"]), "avoidable_penalties": sum(r["avoidable"]),
        "games_with_avoidable_penalty": sum(a > 0 for a in r["avoidable"]),
        "penalties_per_100": round(100 * sum(r["penalties"]) / total, 2),
        "player_pick_share": round(ply / max(1, adv + ply), 4),
        "longest_run": max(r["longest_run"]), "median_longest_run": statistics.median(r["longest_run"]),
        "longest_wait_i": max(r["longest_wait_i"]), "median_longest_wait_i": statistics.median(r["longest_wait_i"]),
        "mix_adversary": share(r["mix_adversary"]), "mix_penalty": share(r["mix_penalty"]),
        "distinct_games": len(set(zip(r["pieces"], r["lines"], map(tuple, r["mix_adversary"])))),
    }


def make_dealer(spec: str, player_net, device) -> tuple[str, object]:
    if spec in ("bag", "counted-bag", "uniform", "sz", "worst"):
        return spec, {"bag": G.Bag, "counted-bag": G.CountedBag, "uniform": G.Uniform, "sz": G.AlternateSZ,
                      "worst": lambda: G.PlayersWorst(player_net, GAMMA)}[spec]()
    kind, _, rest = spec.rpartition(":") if spec.split("=")[0].count(":") else ("", "", spec)
    name, path = rest.split("=", 1)
    if kind == "judge":  # deals what this lines Player would find worst, without avoidable penalties
        return f"{kind}:{name}", G.PlayersWorst(load_player(path, device), GAMMA)
    net = load_adversary(path, device)
    if kind.startswith("tilt"):  # tilt0.03:NAME=CKPT
        return f"{kind}:{name}", G.Tilt(net, float(kind[4:]))
    return (f"{kind}:{name}" if kind else name), {"": lambda: G.Net(net), "avoid": lambda: G.Net(net, avoid=True),
                                                  "fair": lambda: G.FairThenAttack(net)}[kind]()


def penalty_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--picks", type=int, default=3)
    ap.add_argument("--window", type=int, default=70, help="0 = the whole game")
    ap.add_argument("--trigger", default="worsening")
    ap.add_argument("--p-limit", type=float, help="use the chance rule with this p-value")
    ap.add_argument("--carry", action="store_true", help="chance rule: carry the history between matches")


def penalty_order(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--order", action="store_true", help="the stricter chance rule, which also tests the order (order.py)")


def penalty_from(args) -> PenaltyConfig:
    return PenaltyConfig(args.threshold, args.picks, args.window or None, args.trigger, p_limit=args.p_limit, carry=args.carry, order=args.order)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", action="append", required=True, help="NAME=CKPT")
    ap.add_argument("--dealer", action="append", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first SKIP seeds, to use fresh ones")
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--seeds", choices=("val", "eval"), default="val")
    ap.add_argument("--random-penalty-picks", action="store_true")
    ap.add_argument("--fast", action="store_true", help="half-precision convolutions, as in training")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    penalty_args(ap)
    penalty_order(ap)
    args = ap.parse_args()
    G.EXACT = not args.fast
    cfg, seeds = penalty_from(args), seeds_for(args.seeds, args.skip + args.games)[args.skip:]
    results = []
    for p in args.player:
        pname, path = p.split("=", 1)
        net = load_player(path, args.device)
        for spec in args.dealer:
            dname, dealer = make_dealer(spec, net, args.device)
            t0 = time.perf_counter()
            r = series(net, dealer, seeds, args.cap, cfg, args.device, random_penalty_picks=args.random_penalty_picks)
            row = {"player": pname, "dealer": dname, **summarize(r, args.cap)}
            print(json.dumps(row | {"seconds": round(time.perf_counter() - t0, 1)}), flush=True)
            results.append(row | {"per_game": {k: r[k] for k in ("pieces", "lines", "capped", "penalties", "avoidable")}})
            if args.out:  # after every pairing, so an interrupted run keeps what it has
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps({
                    "seeds": args.seeds, "penalty": asdict(cfg), "random_penalty_picks": args.random_penalty_picks,
                    "command": vars(args), "results": results}) + "\n")


if __name__ == "__main__":
    main()
