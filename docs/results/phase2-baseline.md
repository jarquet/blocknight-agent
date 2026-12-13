# Phase 2 results: linear baseline

Evaluation follows ADR 0003: 100 fixed evaluation seeds, Block Night Zen at speed 1 with hold, step
mode with hard-drop placements. An episode ends at the first top-out or at the 10,000-piece cap
(about 4,000 lines). The evaluation was run on the DGX Sparks on 2026-12-13. Per-game data is in
`docs/results/phase2/`.

## Mean lines per episode (games reaching the cap, out of 100)

| Misplays | Dellacherie (hand-tuned) | CEM run 1 | **CEM run 2 (baseline)** |
|---|---|---|---|
| none | 3,999 (100) | 3,999 (100) | **3,999 (100)** |
| 5% | 3,875 (95) | 3,959 (99) | **3,998 (100)** |
| 10% | 391 (0) | 741 (0) | **770 (1)** |

Median lines at 10% misplays: Dellacherie 281, run 1 634, run 2 591.

Survival at 10% misplays, as the fraction of games still alive after N pieces:

| Pieces | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|
| Dellacherie | 0.34 | 0.12 | 0.05 | 0.02 | 0.01 |
| CEM run 2 | 0.66 | 0.40 | 0.25 | 0.12 | 0.05 |

## Phase 2 status

- **Done criterion (≥1,000 lines per game): met.** With clean play, every game reaches the 10,000-piece
  cap without a single top-out. That holds even for the untuned Dellacherie weights.
- The baseline for Phase 3 is **CEM run 2**: `train/baseline_cem/weights.json`, from
  `python -m train.baseline_cem.cem --generations 40 --population 100 --games 16 --cap 3000 --misplay 0.1 --seed 2`.
  It roughly doubles Dellacherie's survival under 10% misplays.
- The two independent CEM runs (seeds 1 and 2) agree within noise: 741 vs 770 mean lines at 10%.
  Their weights differ, though. Several features are strongly correlated, so different weight
  vectors score positions about the same.

## The bar for Phase 3

The learned agent must beat 770 mean lines at 10% misplays, and must match 100/100 capped games at 5%
and with clean play, on these same seeds.
