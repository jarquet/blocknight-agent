# Adversary overnight run, 2026-12-25 to 12-26

In progress. The answer goes here once the final evaluations are in.

## Phase D: threshold_sd and penalty_picks

Each row is its own Adversary, fine-tuned for 6,000 steps from the 3.0 sd / 3 picks network (`c6`), against v1 on
100 validation games, cap 1,000. "Never on purpose" is the same network with avoidable penalties forbidden.

| threshold_sd | penalty_picks | median pieces (mean) | capped | penalties per 100 | Player's picks | never on purpose: median (mean) |
|---|---|---|---|---|---|---|
| 2.5 | 1 | 158 (155) | 0 | 7.3 | 7.2% | 287 (334) |
| 2.5 | 3 | 225 (235) | 0 | 4.5 | 13.3% | 336.5 (400) |
| 2.5 | 5 | 261 (291) | 0 | 3.2 | 16.0% | 335.5 (444) |
| 3.0 | 1 | 153 (156) | 0 | 4.2 | 4.1% | 151.5 (179) |
| 3.0 | 3 | 192 (205) | 0 | 2.8 | 8.1% | 165 (191) |
| 3.0 | 5 | 213.5 (228) | 0 | 2.5 | 12.3% | 217 (229) |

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
- 22:51 `adversary_c4` and `c5` stopped: same collapse, so the missing "avoid" experience was not the cause. The
  logs show the damage in the first 250 to 750 steps, before the first top-out: a new stage empties the replay
  and starts all games at piece 0, so about 1,000 updates bootstrap from states with no outcome and erase what
  the network knew. `adversary_c6` (Spark A) and `c7` (Spark B) collect 600 steps with the frozen network before
  the first update, with half the learning rate.
- 23:00 `adversary_c6` no longer collapses and is improving (validation mean 345 to 283 pieces). `c7` (discount
  0.985) was much worse and was stopped. `adversary_c8` (Spark B) tries 20-step returns: with 5-step returns a
  top-out 250 pieces away needs 50 rounds of bootstrapping to reach the opening.
- 23:10 to 23:26 PPO tried on Spark B (`ppo1`, `ppo2`): it works, but no better or faster than `c6`. Stopped.
- 23:25 `adversary_c6` at step 10,500 (still running) takes v1 out after a median of 213 pieces (mean 218) on the
  validation seeds. The scripted dealers need 278 (avoid) and 693 (fair, then attack). It now breaks the rule
  half as often as before (3.2 penalties per 100 pieces).
- 23:35 `adversary_c6` finished (best: step 15,000, validation mean 196). Phase D started on Spark A by itself.
- 23:25 to 23:57 `rounds_b` Player half of round 1 (Spark B): the new Player lasts a mean of 458 pieces against
  `c6` at step 10,500, where v1 lasts 218. Its normal play at 10% misplays slipped from 891 to 783 lines on the
  validation seeds, and it still lost no game at 5%.
- 00:05 Because of that slip, the rounds on Spark A will give normal 7-bag play 576 of the 1,024 games instead of
  416 (Adversary games 352 instead of 512). `rounds_b` keeps the old split, so the two can be compared.
- 00:05 First Phase D pair (3 picks) at step 4,500: 214 pieces at 3.0 sd, 254 at 2.5 sd. Both got worse than `c6`
  (196) at the start of the fine-tune and are recovering.
- 00:32 Phase D, validation mean against v1 so far: 206 (3.0 sd, 3 picks), 232 (2.5 sd, 3 picks), 150 (3.0 sd, 1 pick,
  step 4,500), 219 (2.5 sd, 1 pick, step 3,000). With one pick the Adversary breaks the rule more often (4.6 to
  8 penalties per 100 pieces) and gains from it. The two settings with 5 picks are next.
- 00:29 `rounds_b` round 1 finished: the Adversary went from a mean of 362 to 317 pieces over v1, p1 and the new
  Player, still improving slowly when its 30 minutes ended. Round 2 (Player half) is running.
- 00:37 `rounds_b` round 2: the Player's validation score is improving (mean 544 against `adversary_00b`, 369 against
  `adversary_01`), normal play steady at 793 lines. Script for the held-out matrix written, not run yet.
- 00:53 Phase D: both 1-pick settings finished (validation means 150 at 3.0 sd, 162 at 2.5 sd); the 5-pick pair is
  training. `rounds_b` round 2: the Player gets better against the Adversaries, but its normal play at 10% misplays
  slips again (793, 752, 732 lines), so `rounds_b` also moves to the mix with more normal play from its next half
  round. Its last half round may now end at 06:00.
- 01:01 `rounds_b` restarted with the new mix; its Adversary half of round 2 is running. The round 2 Player reached a
  mean of 590 against `adversary_00b` and 461 against `adversary_01`, with 738 lines in normal play at 10% misplays.
- 01:08 Phase D, 5 picks at step 4,500: 230 (3.0 sd) and 300 (2.5 sd). More picks for the Player help it, as expected.
- 01:16 Phase D finished (100 validation games each against v1, table above). `rounds_a` (Phase E on Spark A)
  started by itself. At 01:27 its Player keeps 817 lines in normal play at 10% misplays with the new mix.
- 01:47 `rounds_a` round 1, Player half done: with the new mix it is as good against the Adversary as `rounds_b`'s
  round 1 Player (mean 452 against `c6`, v1 has 196) and keeps v1's normal play (893 lines at 10% misplays; v1 has 891).
  This number moves by about 100 lines between neighboring checkpoints, so differences below that mean little.
- 01:31 `rounds_b` round 2 finished: `adversary_02` takes out all three Player versions it was tested on after a
  median of about 280 to 300 pieces. Round 3 is running with the new mix: normal play back up to 816 lines.
- 02:03 `rounds_b` round 3, Player half: hardly any gain against the newest Adversary (mean 304 to 307 pieces), some
  against the one before it (445 to 552). The Player may be close to what this network can do against these picks;
  even plain S/Z alternation tops it out after a mean of about 380 pieces.
- 02:08 Both Sparks healthy. ADR 0013 updated with what training taught us.
- 02:18 Full test suite rerun on the PC: 77 passed (including the new adversary tests).
- 02:28 `rounds_a` round 1 finished (Adversary mean over three Players 315), round 2 running, normal play 854 lines.
  On Spark B `adversary_03` does better with avoidable penalties forbidden (238 to 272) than on its own choice
  (290 to 313): at 3 sd the penalties it takes are now a mistake, not a tactic. The final matrix will play both.
- 02:33 `adversary_03` on Spark B stopped improving after step 4,000 (validation means 312, 290, 313, 334). From its
  next Adversary half, Spark B uses half the learning rate (2.5e-5, changed only in that Spark's copy of
  `adversary_rounds.json`). Spark A keeps 5e-5 as the comparison. The best checkpoint is kept either way.
- 02:53 `rounds_b` has leveled off: `player_04` gains nothing on `adversary_03` (mean 297 to 310 over 6,000 steps) and
  the newest pair stays near 300 pieces, while normal play is at 722 to 738 lines. After this half round Spark B
  continues with longer ones: 45 minutes for the Adversary and 90 for the Player. `rounds_a` is still moving:
  `player_02` went from 369 to 466 against `adversary_01`, with 828 lines in normal play.
- 03:08 `player_04` on Spark B did not get better against the Adversary and lost normal play (625 to 738 lines at 10%
  misplays). The long Player half there will use half the learning rate (1.5e-5) and 704 of 1,024 games of normal
  play (changed only in that Spark's copy of `player_rounds.json`).
- 03:31 On Spark B the gap keeps growing: `adversary_04` needs 305 pieces with its own choices and 214 with avoidable
  penalties forbidden. Taking a penalty now costs it about a third. The Player only ever trained against the weaker
  version, so Spark B's next rounds are "careful": half of the Player's Adversary games are against the filtered
  version, and the Adversary trains mostly on filtered games and is chosen by them. Spark A stays with the plain rounds.
  A short smoke run on Spark B passed for the Player half; the Adversary half started but the smoke run's time limit
  ended it before its first validation.
- 03:42 Half the learning rate works: `adversary_04` on Spark B reached 258 pieces over the three newest Players (196
  filtered), the best so far. Spark A also uses 2.5e-5 from its round 3 Adversary half (changed in that Spark's copy).
- 03:53 `adversary_04` keeps improving: 220 pieces on average over the three newest Players, all within 5 pieces of
  each other in the median. On Spark A `player_03` went from 433 to 520 against `adversary_02`, normal play 833 lines.
- 04:21 `adversary_03` on Spark A improves with the lower learning rate too (380 to 312 pieces). On Spark B the Player
  still does not gain on `adversary_04` (227, 219, 214, 221 pieces over 12,000 steps), while its normal play recovers
  with the new mix (706 to 772 lines).
- 04:35 Cross-play of the two lineages on 64 validation games (cap 600, half precision). `adversary_04` of `rounds_b`
  takes every Player out at about the same point: v1 after a mean of 223 pieces, the trained Players after 217 to 235.
  Against weaker Adversaries the trained Players do last longer (`rounds_a`'s `adversary_03`: v1 236, others 290 to 349).
- 04:38 Ended the round 5 Player half on Spark B early (18,000 steps without a gain on `adversary_04`), kept its best
  checkpoint and went on with the Adversary half, which still improves.
- 04:53 `adversary_05` on Spark B (careful half): 183 pieces filtered after 4,000 steps, from 196 at step 2,000.
- 05:01 `adversary_05` at 165 pieces filtered after 6,000 steps. `rounds_a` round 4: `player_04` gains a little
  (`adversary_02` 591, `adversary_03` 342); its Adversary half runs until about 05:30. Spark B stops after
  `adversary_05`, so that both Sparks can start the held-out evaluations at about 05:30.
- 05:23 `rounds_b` finished with `adversary_05`: 160 pieces over the three newest Players with avoidable penalties
  forbidden. Choosing the Player before touching the held-out seeds: all Players against b5, a3 (both also filtered),
  c6 and S/Z on 100 validation games; the best mean wins, among those with at least 90% of v1's normal play.
- 05:28 `rounds_a` finished with `adversary_04` (249 pieces over three Players). Training is over on both Sparks.
- 05:33 ADR 0003 evaluation of a3 and a1 started on Spark A. HELD-OUT SEEDS, first use: the final Player x Adversary
  matrix (every version, comparison dealers, every Adversary also filtered), started on Spark B after the validation
  games and on Spark A after ADR 0003.
- 05:35 Player chosen on validation: `a3` (`rounds_a`, round 3), mean 317 over the six dealers, v1 238. `a4` had 329 but
  only 86% of v1's normal play. The versions lie close together (297 to 329), so this is a narrow pick.
  HELD-OUT SEEDS, second use: the six Phase D Adversaries against v1 and a3, on Spark A.
- 05:53 Held-out matrix: v1, a1 and b5 done or nearly so, the rest is running on both Sparks. a1 and a3 survived all
  100 clean ADR 0003 games to the cap; the runs with misplays continue.
- 06:08 Phase D repeated on held-out seeds: same picture as on validation. ADR 0003 at 5% misplays done, 10% running.
- 06:15 ADR 0003 (100 games, cap 10,000, fp32): a3 and a1 both pass, 100/100 capped clean and with 5% misplays. At 10%
  misplays: a3 1,611 mean lines, a1 1,956, v1 2,653 (baseline 770). Both are weaker than v1 there.
