# ADR 0002: Simulator design and the batched-sim framework (PyTorch)

Status: accepted, 2026-12-12

## Context

Phase 1 needs a rules-exact simulator of Block Night 0.3.10 (ADR 0001) in two forms: a readable
reference and a batched GPU version for training on the DGX Sparks (GB10, ARM64, CUDA 13). The
brief leaves the batched framework open: PyTorch or JAX.

## Decisions

### 1. Ground truth is Block Night's own engine, checked by an oracle

`sim/reference/` is a line-by-line Python port of `core/rules/Engine.kt`, `core/model/Piece.kt`,
`core/random/*` and `core/search/Placements.kt`. `tools/oracle/` compiles those Kotlin files from the
pinned commit and writes replay logs (`testdata/oracle/`). The Python port reproduces them bit for bit:

- 200 random games played tick by tick with random inputs (225k ticks across Zen, Marathon, Sprint,
  and Ultra, speeds 1–15, hold on and off, random openings and starting boards), comparing a hash of
  every state field after every tick.
- 200 step-mode games (about 20k pieces, random and greedy play, including quads, T-spins, perfect
  clears, and Sprint wins), comparing Block Night's full placement list and the state after each lock.

### 2. The agent acts once per piece, in step mode, over hard-drop placements

Training uses step mode (`Engine.lockAndSpawn`, the same mode Block Night's own solver uses): no
gravity, no lock delay, no ARE. The action set is what the phone's button controller will do:
optional hold, then 0, 1, 2 (CW) or 1 (CCW) rotations at the spawn height, then shifts, then hard
drop. Placements that cover the same cells are deduplicated, keeping the first.

- Why not the full BFS set (tucks and spins)? Executing a tuck on the phone needs precise timing
  against gravity, which is fragile from screen-reading. At Zen speed 1 a piece falls one row per
  second, so hard-drop placements are always reachable before gravity matters. We can add tucks later.
- The phone runs speed 1 Zen, so the tick-level rules only matter for the controller (Phase 4), and
  the reference sim already covers them.

Block Night's `PlacementFinder` deduplicates final positions with a key that ORs sign-extended x and
y, so it merges distinct placements when x or y is negative. `find_placements(kotlin_compat=True)`
reproduces that for the oracle tests. Our default key is exact.

### 3. The batched sim uses PyTorch

`sim/vectorized/env.py` holds N games as tensors. It exposes `slots` (88 fixed action slots: hold × 4
rotation sequences × 11 columns, masked), `afterstates` (every slot locked and the next piece spawned,
for value-network scoring), and `step`. The SplitMix64 bag randomizer runs on int64 tensors.

PyTorch over JAX because:

- **Spark support.** NVIDIA ships multi-arch NGC PyTorch containers built for CUDA 13 and GB10, which
  is what the brief prefers. I found no official JAX CUDA 13 aarch64 or sm_121 support statement;
  community reports say JAX runs but the support path is less certain.
- **Export.** Phase 3 needs ONNX for ONNX Runtime Android. `torch.onnx` is first-party, while JAX
  needs an extra conversion step (jax2tf, then tf2onnx).
- **One framework.** The sim and the value network run in the same process and framework, with no
  copies between them.

JAX's advantage, whole-program `jit` fusion, matters less here: the sim is integer gather and scatter
work, and the current eager version already reaches 0.47M afterstates/s on a 4 GB laptop GPU.
`torch.compile` and CUDA graphs are available if the Spark falls short of 1M/s.

Dev machines get CUDA torch wheels from uv (`[tool.uv.sources]`). On the Sparks, the training
account deliberately has no Docker access, because the docker group is root-equivalent. So instead of
the NGC container we use a venv with the PyTorch `cu130` aarch64 wheel
(`pip install torch --index-url https://download.pytorch.org/whl/cu130`). It runs on the GB10
(sm_121) under driver 580 / CUDA 13.0. The container is still an option if that ever changes.

## Results

- Agreement: 10,000 seeded games, 522,742 pieces, and 19.3M placements, with batched and reference
  in lockstep and every slot and state field equal (`python -m sim.vectorized.agreement`,
  log in `docs/results/agreement-10k.log`). A smaller version runs in `tests/test_vectorized.py`.
- Throughput: 1.5M afterstates/s on one DGX Spark (target ≥1M), and 0.47M on the dev RTX 3050.
  See `docs/results/phase1-throughput.md`.

## Consequences

- Any change to the rules must land in the reference first, be re-verified against the oracle,
  and then be mirrored in `sim/vectorized` (the agreement test catches drift).
- Tick-level behavior (DAS, gravity, lock delay) is tested only in the reference sim. The controller
  in Phase 4 will rely on it.
