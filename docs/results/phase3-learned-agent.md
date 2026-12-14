# Phase 3 results: learned agent

Versioned checkpoint: `train/value_rl/checkpoints/v1.pt`
(sha256 `361e894c900e32258c57becb10a4ba1eb487c4f8fe15143c2d94e0a83a6b5538`, 0.86 MB, 215k parameters).
Method: ADR 0004.

## Result

Standard evaluation (ADR 0003): 100 fixed eval seeds, Zen, cap 10,000 pieces, one run each.

| Agent | Clean | 5% misplays | 10% misplays |
|---|---|---|---|
| Baseline (CEM run 2) | 100/100 capped | 100/100 capped, 3,998 lines | 770 lines, 1 capped |
| **Learned v1** | 100/100 capped | 100/100 capped, 3,997 lines | **1,980 lines**, 20 capped |

v1 meets the Phase 3 bar: it matches the baseline clean and at 5% misplays, and clears 2.6× the lines at
10% misplays (median 1,704 vs the baseline's mean of 770).

## How v1 was made

1. Pretraining (`train/configs/value_small_nobonus.json`): 150k steps × 1,024 games on one DGX Spark,
   about 4 h. Lines-only reward. Best checkpoint chosen by validation at 10% misplays.
2. Fine-tuning (`train/configs/value_finetune.json`): from step 1's best, learning rate 3e-5, 35k steps.
   Checkpoint chosen by validation games that must all survive at 5% misplays; v1 is step 20,000.

Validation uses 64 seeds from the training seed stream; the trainer asserts they do not overlap the
evaluation seeds.

## All evaluations run on the eval seeds

Being explicit about how often the evaluation set was used, since each look is a chance to overfit it:

| Checkpoint | Clean | 5% | 10% | Files |
|---|---|---|---|---|
| Run 1, 20k steps (lines-only) | n/a | n/a | 653 lines | not kept |
| Run 1, 60k steps, both variants | n/a | n/a | 293 / 407 lines | not kept |
| Run 2 best, lines-only | 100/100 | **99/100** | 2,072 lines | `phase3/run2-linesonly-*` |
| Run 2 best, survival bonus | 100/100 | **98/100** | 1,950 lines | `phase3/run2-bonus-*` |
| Fine-tuned, lines-only (**v1**) | 100/100 | 100/100 | 1,980 lines | `phase3/v1-*` |
| Fine-tuned, survival bonus | 100/100 | 100/100 | 1,770 lines | `phase3/v1b-*` |

The run 2 shortfall at 5% is what prompted fine-tuning with a 5%-survival validation rule. Choosing
between the two fine-tuned models was done by validation score (1,484 vs 1,461), not by these numbers;
both pass. So the evaluation set influenced one decision (do more training), not checkpoint selection.

## Observations

- Fitted TD is unstable: run 1 peaked around 20k steps and then fell by half. A lower learning rate,
  a Polyak-averaged target net, and keeping the best validated checkpoint fixed it.
- The per-piece survival bonus did not help; lines-only did slightly better.
- At 10% misplays the agent still loses most games eventually. 10% is a harsh stand-in for the phone
  until Phase 6 measures the real error rate.
