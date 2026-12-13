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

## DGX Spark (GB10), torch 2.15.0+cu132 in a user venv (no Docker), 2026-12-13

Both Sparks run driver 580.196.07 (CUDA 13.0). The torch wheel comes from the PyTorch `cu130` index
and runs on this driver.

Spark A:

| Games in parallel | Afterstates/s | Pieces/s | Peak GPU memory |
|---:|---:|---:|---:|
| 1,024 | 1.12M | 28.1k | 0.4 GB |
| 4,096 | 1.51M | 38.0k | 1.6 GB |
| 16,384 | 1.52M | 38.3k | 6.5 GB |
| 32,768 | 1.51M | 37.9k | 12.9 GB |

Spark B, batch 4,096: 1.53M afterstates/s.

**The target of ≥1M afterstates/s on one Spark is met.** Throughput flattens out after a batch of
4,096. Eager PyTorch is bound by kernel launches at that point, so `torch.compile` or CUDA graphs are
the next lever if training needs more. On Spark A the full test suite (30 tests, including the slow
oracle replays) and a 1,000-game agreement run on the GB10 GPU both pass.
