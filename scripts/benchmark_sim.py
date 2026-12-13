"""Throughput of the batched sim: afterstates generated per second (the training loop's inner cost).

Each iteration enumerates every hard-drop placement of every game, locks each one and spawns the
next piece (env.afterstates), then plays a random valid placement (env.step). Finished games are
reset. Reports valid afterstates/sec, pieces/sec, and peak GPU memory.

    python scripts/benchmark_sim.py --batch 1024 --iters 50
"""

from __future__ import annotations

import argparse
import random
import time

import torch

from sim.reference import engine as E
from sim.vectorized import env as V


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[256, 1024, 2048])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
    for n in args.batch:
        r = random.Random(0)
        rules = [E.Rules(mode=E.Mode.ZEN, speed_level=1, seed=r.randrange(1 << 62)) for _ in range(n)]
        b = V.reset(rules, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        gen = torch.Generator(device=device).manual_seed(0)
        afterstates = pieces = 0
        for i in range(args.iters + 3):
            if i == 3:  # warm-up done
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                afterstates = pieces = 0
            s, after = V.afterstates(b)
            score = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid, -1)
            b = V.step(b, score.argmax(1), s)
            afterstates += int(s.valid.sum())
            pieces += n
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        print(f"batch {n:5d}: {afterstates / dt:12,.0f} afterstates/s  {pieces / dt:10,.0f} pieces/s  "
              f"avg {afterstates / pieces:.1f} placements/piece  peak mem {mem:,.0f} MiB")


if __name__ == "__main__":
    main()
