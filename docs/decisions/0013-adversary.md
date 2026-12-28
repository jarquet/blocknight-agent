# ADR 0013: BlockNightAdversary, a second model that deals the pieces

Status: accepted for the simulator, evaluation and training (Phases A to E), 2026-12-25.
The phone and the game fork: 2026-12-26, see the last section.

## Context

A second model, the Adversary, chooses which piece comes next and tries to make the Player top out. It has no
hard limits. If its picks stray too far from uniform, the Player chooses the next few pieces.

## Decisions

### Turn order and queue

- `sim/reference/engine.py` has a writable queue (`start_dealt`, `deal`), and `sim/vectorized/env.py` mirrors
  it. The batched version stores it as a ring in the existing `opening` tensor and marks such games with a
  new `dealt` flag, so the seeded path runs the same code as before.
- One preview piece. A game starts with two pieces from the seeded 7-bag, which are not counted.
- **First hold.** With the hold slot empty, a hold uses up two queue entries. The second one is a filler from
  the seeded 7-bag, uncounted, at most once per game. This keeps the prototype's choice. The alternative, the
  Adversary choosing both, would make it commit a turn ahead. The filler is replaced by the next pick
  unless the Player makes its first hold.

### Penalty rule

- `sim/reference/penalty.py` is the source of truth, copied from the instructions.
  `sim/vectorized/penalty.py` is the batched port and uses float64 with the same order of operations, so the
  two give identical skews. `testdata/vectors/penalty.json` is the contract for the Kotlin port.
- Pieces count when they are dealt into Next, not when they are placed.
- The state lives beside the game batch, not in it: a pick is made once per turn, so the history does not have
  to travel through the afterstate expansion.

### The Player's penalty picks

For each shape, the best placement value if that shape were Next; the Player takes the highest. The
convolutions run once and the head seven times, except while the hold slot is empty, where a first
hold would place Next itself and the game is expanded seven times.

### Training

- **Adversary** (`train/adversary/train_adversary.py`): n-step double Q-learning on 7 outputs, one per shape.
  Reward 1 for a top-out, discount 0.99, 5-step returns, potential-based shaping on stack height and holes, no
  cost for penalties. During a penalty the target bootstraps from the pick the Player made.
- **Starting from a trained network needs a warm-up.** Every new stage empties the replay and starts all games
  at piece 0. The first few hundred updates then see no finished game, bootstrap only from the network's own
  estimates and erase what it knew (four runs collapsed this way). `warmup_steps` collects 600 steps with the
  frozen network before the first update, and the learning rate is halved.
- 30% of the Adversary's training games play its picks with avoidable penalties forbidden, for experience only.
- PPO (`train_adversary_ppo.py`) also works, but was no better or faster than Q-learning in 15 minutes of
  training, so the rounds use Q-learning.
- **Normal play in the Player's mix.** With 416 of 1,024 games on the 7-bag, normal play at 10% misplays drifted
  down by 10 to 17%. With 576 it holds better, at no visible cost against the Adversary.
- **Player** (`train/adversary/train_player.py`): the TD rule of ADR 0004, same network and inputs, with some
  games against dealers and the rest normal 7-bag games with the ADR 0004 noise.
- **Rounds** (`train/adversary/rounds.py`): the two in turns, against a pool of earlier versions.
- Network heads run in fp32: the Player's values reach about 40, where bf16 resolves only 0.25. Training uses
  half precision for the convolutions only (2.4 times faster); reported matchups are fp32 throughout.

### Scripted dealers

The prototype's dealers were a network trained without the penalty rule plus a filter. We rebuild them the
same way from stage 0 of the Adversary's curriculum:

- **avoid**: that network's best shape among those that start no penalty.
- **fair**: the 7-bag for the first 300 pieces, then *avoid*.

### Seeds

The matchups use their own held-out seeds, and separate validation seeds for choosing checkpoints
(`train/adversary/match.py`). Neither overlaps the 100 standard evaluation seeds of ADR 0003.

## Update, 2026-12-26: the chance rule, and playing to win

**One threshold for the rule.** The count rule sees only how often each shape came, so an Adversary can deal long
repeats under it. The chance rule (`sim/vectorized/chance.py`) replaces it with a single p-value: how unlikely the
recent picks are from a dealer that picks each shape with chance 1/7. It takes the smallest of seven tests (spread,
commonest shape, rarest shape, S plus Z, repeats, current run, longest current wait), corrected by simulation for looking at
seven. A pick is penalized if it leaves the p-value below the limit and pushes one of the offending tests away from random.
The first version penalized a pick only if a test got worse than before it. That left a steady state free of charge: in a full window a new S replaces
an old S and nothing changes. An Adversary found it within 12,500 steps, paid once, and dealt about 90% S and Z from then on. The count rule's "worsening" trigger has the
same gap. `tests/test_chance.py` now checks that lopsided dealers never stop paying.
First settings: 1%, the last 280 picks, history carried between matches, 3 penalty picks. Not settled yet.
It has no pure-Python reference class or shared test vectors yet; `tests/test_chance.py` checks its features against plain Python
and its odds against exact ones.

**A Player that plays to win** (`train/adversary/win.py`, `train_player_win.py`). Its output is the chance of reaching the piece cap,
not future lines, and it has ten more inputs for the match state: recent shape counts, penalty picks left, pieces left. It is a separate network for this
mode; v1 stays as it is. Results are in `docs/results/adversary-overnight.md`.

**Always a way out.** The tests can demand different shapes at once. The picks that offend the fewest tests are then free, so no state forces a penalty.

**Training the Adversary under this rule.** It learned nothing while it could take penalties (they cost it three quarters of its picks), or while matches were capped so early that it rarely won.
What worked: never an avoidable penalty (in play, exploration and targets), matches of 600 to 1,500 pieces, lr 2e-5, and a limit of 0.01% first, then 0.1%. Training on at 1% made it weaker,
so the version chosen for 1% is the best one trained at 0.1%.

## On the phone (Phase F, 2026-12-26)

- **One variable.** Jonathan fixed the match at 1,000 pieces; only the threshold is tuned. 0.5% balances the pair in the simulator.
- **The game is the referee.** `rules/MatchRule.kt` in the fork ports the chance rule. It needs no tables of chances, only the smallest value of each test that is
  too unlikely, for each number of picks (`match_limits.txt`, 11 thresholds). The app gets the picks, the waits and which shapes would start a penalty.
- **Picks go by queue position.** After a lock the position after Next is open, and `MSG_PICK` fills it. The spawn waits up to 60 ticks, then the bag deals an uncounted piece.
- **The mode is not `endless`**, unlike the brief's suggestion: a match ends on the first top-out, which is the same event as Zen's first wipe.
- **The app picks, then plans.** The pick is made during the spawn delay, and the Player's move is planned right after it, so nearly every move is ready when the piece appears.
- **The Adversary never takes an avoidable penalty**, as in training. The Player's penalty picks are ported and tested, but do not come up in normal play.
- **Between matches** the game keeps the wins per threshold and the pick history (`match.json`), and writes one line per match to `matches.csv`. The agent always starts
  the next match, whatever the app's "Start a new game after a loss" says.
- The match uses its own two networks, whichever model is chosen in the app.

## The pieces do not look random (2026-12-27)

Jonathan watched matches and said so, and the measurements agree (docs/results/adversary-overnight.md). The chance rule has two gaps:

- **It does not test order.** Within the allowed counts, the Adversary alternates two or three shapes for a while, then moves on to others.
- **Being past the limit is free as long as no pick pushes it further.** The rule's own p-value is under 0.5% after 18% of the picks.

Proposed, not built: the same single p-value threshold, with more tests under it: picks equal to the one 2, 3 and 4 before, how few shapes fill the last 14 and 30 picks, and the
shares over the last 1,000 picks. Both networks then need new training, and the balance at 1,000 pieces has to be measured again. It will move towards the Player.

Built the same day as `sim/vectorized/order.py` (in the simulator only). It works for the looks, but the Player then always wins, at any match length tried. Without Hold the threshold balances the matches
again, near 40% with the current networks. Whether to play without Hold is Jonathan's choice.

## One dial on the odds instead of a rule (2026-12-27, evening; proposed)

Jonathan's intent: the dealer influences the distribution of the pieces, not the pieces; random should let the Player win, full control the Adversary; one dial and no chain of rules. Built in the simulator as
`train/adversary/dial.py`:

- **Odds ∝ exp(q / t).** Among all odds with the same average distance from random, these gain the Adversary the most, so the influence goes where it matters. A plain mix ("its favourite with chance d") needed about twice the influence.
- **The Adversary is trained with that price in the objective** (soft Q-learning), and there is no p-value, penalty or pattern check.
- **Hold goes, Next stays.** With Hold the lean needed is visible in every match. Jonathan is not attached to Hold or to 1,000 pieces.
- **Longer matches buy randomness.** The dial and the piece limit trade off against each other, so one is chosen and the other follows from 50/50.

Open: which pair to use, and the phone version.

## The dial on the phone (2026-12-28; accepted by Jonathan)

- **4,800 pieces, no Hold, dial 0.0335.** Matches that end at exactly 4,800 pieces are harder for the Player than the 50/50 limit from longer ones suggested: it won 38% of 300 simulated matches at 0.03,
  48% of 400 at 0.0325, 52% of 800 at 0.0335, 55% of 400 at 0.0345 and 56% of 300 at 0.035 (validation seeds, `dial.py --cap 4800`).
- **The game draws.** After a lock the agent sends seven odds, the game draws from its own seeded generator and publishes the state again, so the Player plans with the real Next. The game also adds up the evidence
  (log10 of the likelihood ratio) and writes it per match to `matches_dial.csv`. The tally is kept per dial, from zero; `match.json` and `matches.csv` of the penalty rule stay as they were.
- **Shorter pauses, in matches only:** 3 ticks (50 ms) after every lock, line clear or not (before: 6, plus 15 for a line clear). Odds take 2 ms and the plan about 9 ms (at most 25), so both fit.
  Measured: 69 ms a piece instead of 202, and 5.4 minutes for a full match.
- **A match is saved every 50 pieces**, not after each one, to spare the storage at 14 pieces a second.
- **Last tally of the penalty rule** (0.5%, 1,000 pieces): Player 354, Adversary 357.
- **Checks after a bad start** (the Player won 2 of the first 12 matches, about a 1% chance at 52%): a match recorded from the phone and replayed in the simulator gave the same board after 1,500 pieces and the same
  evidence to 2e-6, and 800 simulated matches with the game's own draw (SplitMix64 of the seed and the position, random 64-bit seeds) gave the Player 51%. So no fault was found in the phone version.
- **Turning the phone** made Android rebuild the screen, and the game then started a new match and dropped the old one (once, at 10:38). Now the same match goes on after the countdown.
