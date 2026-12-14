# ADR 0004: Learned agent: afterstate value CNN trained by noise-aware TD

Status: accepted (first version), 2026-12-13

## Context

Phase 3 needs a small network (under ~2 MB exported) that runs on the phone's CPU and beats the Phase 2
baseline on the evaluation seeds, with and without noise (ADR 0003). The brief suggests TD-style value
learning on afterstates.

## Decision

**Model.** `train/value_rl/model.py` defines `ValueNet`: four 3×3 convolutions over the 24×10 occupancy
grid (two of them stride 2), concatenated with a 16-value context vector, then a 128-unit hidden layer
and a scalar output. The context is a one-hot of the next piece, a one-hot of the hold piece (or empty),
and the hold-used flag. The next piece is the first preview slot, which the phone shows. The model has
about 215k parameters (0.86 MB in fp32).

**Policy.** One-ply greedy: for every legal hard-drop placement (ADR 0002), the policy scores
q = lines cleared + γ · V(afterstate), or just the lines cleared if the placement tops out. It plays
the argmax. That is about 40 network evaluations per piece, batched.

**Learning.** Fitted TD(0) with a target network and a replay buffer (`train/value_rl/train.py`).
The target network follows the online one by Polyak averaging (τ = 0.002 per update); learning rate
1e-4, then 3e-5 for fine-tuning.
Each step, the target network scores every candidate of every game. That single pass both chooses the
move and produces the target for the game's previous afterstate:

  y = (1 − p) · max_a q(a) + p · mean_a q(a),

where p is that game's misplay rate. So the value accounts for the share of moves the phone will get
wrong. The reward is lines cleared, and a top-out is terminal (ADR 0003). γ = 0.99.

**Noise injection (robustness).**
- Misplays: a random legal placement replaces the choice. Each game runs at 0%, 5%, or 10%.
- Column-off: 2% of placements land one column left or right of the chosen one.
- Misread cells: when choosing a move, the board the agent scores has 0.1% of its cells flipped. The
  stored training inputs stay clean.

These rates are placeholders until Phase 6 measures the real phone.

**Checkpoint selection.** Fitted TD is unstable (a run's play can halve within a few thousand
steps), so the trainer plays validation games every 5,000 steps and keeps the best as `best.pt`.
Validation seeds come from the training seed stream and are asserted disjoint from the evaluation
seeds. The score is mean lines at the highest misplay level, with a heavy penalty for any validation
game lost at 5% misplays (`val_survival_misplay`).

**Experiments.** Configs live in `train/configs/*.json`. Each run writes `runs/<name>/config.json`, a
`log.jsonl`, and numbered checkpoints. A checkpoint becomes official when it is copied to
`train/value_rl/checkpoints/` with its evaluation results; that copy is the versioned checkpoint.

## Alternatives considered

- **Policy gradient (PPO) over the 88 action slots.** Each decision gets less learning signal than
  scoring afterstates does, and it doesn't reuse the baseline's proven one-ply structure.
- **Distilling the linear baseline.** A cheap warm start if TD from scratch is slow; kept in reserve.
- **Adding hand-crafted features as inputs.** They would make learning easier, but the phone would have
  to compute them too. Revisit if the CNN alone falls short.

## Consequences

- The phone runs the same encode → ValueNet → argmax loop. Phase 4 exports `ValueNet`, and Phase 5 ports
  `encode` and the placement enumerator, which already has shared test vectors.
- Evaluation uses `python -m eval.harness --checkpoint <ckpt>` on the same seeds as the baseline.
