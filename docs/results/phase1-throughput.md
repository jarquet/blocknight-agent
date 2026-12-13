# Phase 1 throughput: batched sim

Measured with `python scripts/benchmark_sim.py`. Each iteration generates every hard-drop afterstate
for every game (lock, line clears, scoring, and next-piece spawn), then plays one random placement.
The setup is Zen at speed 1 with about 40 legal placements per piece. Eager PyTorch with no
`torch.compile`.

## RTX 3050 4 GB Laptop GPU (dev laptop), torch 2.14.1+cu126, 2026-12-12

Measured while the 10,000-game agreement run shared the GPU, so these numbers are slightly low.

| Games in parallel | Afterstates/s | Pieces/s | Peak GPU memory |
|---:|---:|---:|---:|
| 256 | 94k | 2.4k | 0.1 GB |
| 1,024 | 285k | 7.2k | 0.4 GB |
| 2,048 | 385k | 9.7k | 0.8 GB |
| 4,096 | 473k | 11.6k | 1.6 GB |

CPU only (same laptop, 22 threads), batch 1,024: 111k afterstates/s.

## DGX Spark

Pending: this needs access to the Sparks. The target is ≥1M afterstates/s.
