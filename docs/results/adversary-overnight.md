# Adversary overnight run, 2026-12-25 to 12-26

In progress. The answer goes here once the final evaluations are in.

## Working log (Pacific time)

- 20:58 Phase A code done. 21:05 both 10,000-game agreement runs pass, normal and Adversary mode
  (`docs/results/adversary/agreement-10k-*.log`). 21:06 the full test suite passes (69 tests).
- 21:10 Phase B measured on validation seeds (`docs/results/adversary/phaseB/`).
- 21:13 Phase C run `adversary_c` starts on Spark A; Player run `player_scripted0` starts on Spark B.
- 21:29 `player_scripted` replaces it once the no-penalty Adversary (a0) exists to build the scripted dealers.
- 22:09 `adversary_c` stopped: 7,000 steps at 3 sd without real progress (validation median 246 to 261). The same
  network did better with the "avoid" filter on top (230), so its penalties were mistakes. Cause: at a discount
  of 0.985 a top-out 250 pieces away is worth 0.02, below the network's error.
- 22:09 `player_scripted` stopped after 12,000 steps, no gain since step 9,000. Best checkpoint = p1.
- 22:09 `adversary_c2` (Spark A: discount 0.99, 8-step returns) and `adversary_c3` (Spark B: 0.995, 12-step) start
  from `adversary_c`'s 4 sd stage.
- 22:33 `adversary_c2` and `c3` stopped: after the switch to 3 sd they broke the rule all the time (13 to 17
  penalties per 100 pieces), never topped v1 out, and so had nothing to learn from. `adversary_c4` (Spark A) and
  `c5` (Spark B) restart with 40% of the training games played with the "avoid" filter, as a source of
  experience only. The trained policy itself has no filter.
