# ADR 0003: Baseline agent, episode definition, and evaluation protocol

Status: accepted, 2026-12-13

## Context

Phase 2 needs a non-learned baseline evaluated on a fixed seed set, with a target of ≥1,000 lines per
game in the clone's chosen mode (Block Night Zen, speed 1, with hold; ADR 0001). Zen has no game-over
screen. A lock-out or spawn block-out wipes the bottom 10 rows and play continues. Only a hold swap
into a blocked spawn ends the run (rules spec §9). So "lines per game" needs a definition.

## Decisions

### Episode

An episode is one Zen game played in step mode with hard-drop placements (ADR 0002), from a fresh
board. It ends at the **first top-out**: a lock-out (Zen clear), a spawn block-out (Zen clear), or a
hold-swap block-out (a real loss). It also ends at a **piece cap**, and the harness reports how many
games reached the cap. A Zen clear is what a viewer of the phone would call losing, so counting it as
the end of the game is the honest measure.

### Evaluation

`eval/harness.py` plays games seeded by `eval_seeds(n)`: SplitMix64 mixes of a fixed base, so every
agent sees the same piece sequences. It reports mean, median, and minimum lines; mean and median
pieces; the capped count; and a survival curve by pieces played. The standard evaluation is 100 games
with a 10,000-piece cap (about 4,000 lines).

The harness can also replace the agent's choice with a uniformly random legal placement with
probability p (`--misplay`). This is a crude stand-in for the phone's misreads and missed inputs,
until Phase 6 measures the real error rates.

### Baseline

The baseline is a greedy one-ply linear evaluator over 13 hand-crafted afterstate features:
Dellacherie's six, plus hole depth, rows with holes, aggregate height, bumpiness, max height, lines,
and a top-out indicator with a fixed weight of −10⁶. It chooses among all hard-drop placements,
including the hold alternatives, so it uses the current piece and hold but not the preview.

- Dellacherie's published weights already reach the Phase 2 bar: 100/100 games survive the
  10,000-piece cap with no top-out, about 4,000 lines each.
- With clean play saturated, weights are tuned by the cross-entropy method (`train/baseline_cem/cem.py`)
  under 10% misplays. There, games end in hundreds to a few thousand pieces, which gives a fitness
  signal. Results are in `docs/results/phase2-baseline.md`.

### The bar for Phase 3

The learned agent must beat the baseline on the standard evaluation with and without misplays. Clean
play reaches the cap for both, so in practice the comparison is the noisy evaluations. The current
bar is CEM run 2's 770 mean lines at 10% misplays, with 100/100 games reaching the cap at 5% and
with clean play.

## Consequences

- When Phase 6 measures real-phone error rates, replace the misplay model with them. The bar moves too.
- The baseline ignores the preview. A 2-ply search with the preview is a cheap upgrade if Phase 3
  needs a stronger bar.
