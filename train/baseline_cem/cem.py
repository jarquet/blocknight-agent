"""Cross-entropy-method tuning of the linear baseline's weights on the batched sim.

Each generation samples a population of weight vectors from a diagonal Gaussian, plays every
candidate on the same few training seeds (all candidates x seeds in one batch), keeps the elite
fraction by mean lines cleared before the first top-out, and refits the Gaussian, adding decaying
noise (Szita & Lorincz 2006) so it does not collapse early.

    python -m train.baseline_cem.cem --generations 30 --population 100 --games 8 --cap 3000 --misplay 0.1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from eval.harness import linear_policy, play
from sim.reference.rng import to_i64

from .features import F, NAMES

OUT = Path(__file__).resolve().parent


def training_seeds(seed: int, generation: int, games: int) -> list[int]:
    """Fresh game seeds for one CEM generation; never the fixed evaluation seeds (tested)."""
    rnd = random.Random(seed * 1_000_003 + generation)
    return [to_i64(rnd.getrandbits(64)) for _ in range(games)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--population", type=int, default=100)
    ap.add_argument("--elite", type=float, default=0.1)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--noise", type=float, default=4.0, help="extra variance, decays linearly to 0")
    ap.add_argument("--misplay", type=float, default=0.0, help="random-placement probability (see eval.harness)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(OUT / "weights.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    mean = torch.zeros(F)
    std = torch.full((F,), 10.0)
    best = {"fitness": -1.0}
    log = []
    saturated = 0
    for g in range(args.generations):
        t0 = time.perf_counter()
        noise = args.noise * max(0.0, 1 - g / (args.generations * 0.8))
        pop = mean + torch.randn(args.population, F) * (std ** 2 + noise).sqrt()
        pop[:, NAMES.index("topped_out")] = -1e6  # never top out on purpose
        seeds = training_seeds(args.seed, g, args.games)
        all_seeds = seeds * args.population  # game i plays candidate i // games
        cand = torch.arange(args.population).repeat_interleave(args.games)
        weights = pop[cand]
        result = play(linear_policy(weights), all_seeds, args.cap, args.device, misplay=args.misplay,
                      noise_seed=args.seed * 1000 + g)
        lines = torch.tensor(result["lines"], dtype=torch.float).view(args.population, args.games)
        fitness = lines.mean(1)
        order = fitness.argsort(descending=True)
        n_elite = max(2, int(args.population * args.elite))
        elite = pop[order[:n_elite]]
        mean, std = elite.mean(0), elite.std(0)
        if fitness[order[0]] > best["fitness"]:
            best = {"fitness": float(fitness[order[0]]), "weights": pop[order[0]].tolist(), "generation": g}
        entry = {"generation": g, "best": float(fitness[order[0]]), "elite_mean": float(fitness[order[:n_elite]].mean()),
                 "population_mean": float(fitness.mean()), "capped": int(sum(result["capped"])),
                 "seconds": round(time.perf_counter() - t0, 1)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        _save(args, mean, std, best, log)  # checkpoint every generation
        # Stop once every elite candidate survives every training game to the cap: no signal left.
        elite_capped = torch.tensor(result["capped"]).view(args.population, args.games)[order[:n_elite]].all()
        saturated = saturated + 1 if bool(elite_capped) else 0
        if saturated >= 3:
            print("elite saturated at the cap for 3 generations; stopping", flush=True)
            break
    _save(args, mean, std, best, log)
    print("wrote", args.out)


def _save(args, mean, std, best, log) -> None:
    final = {"names": list(NAMES), "weights": mean.tolist(), "std": std.tolist(), "best_single": best,
             "args": vars(args), "log": log}
    Path(args.out).write_text(json.dumps(final, indent=1) + "\n")


if __name__ == "__main__":
    main()
