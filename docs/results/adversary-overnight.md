# Adversary overnight run, 2026-12-25 to 12-26

## Update, December 28, evening: ten hours on the phone

**Player 80, Adversary 70 at dial 0.0335** (53% for the Player, 95% range 45 to 61%; the simulator says 51 to 52%). No reason to move the dial.

Pieces dealt in 75 complete matches since 2:48 PM (256,955 pieces), next to a random dealer. The PC replayed each match from its seed and all 75 agree with the phone
(pieces, lines, evidence, recorded pieces). Three more parted from the phone at a near tie and are left out.

| | All | Adversary won (34), last 100 pieces | Adversary won, before that | Player won (41) | Random |
|---|---|---|---|---|---|
| I | 13.8% | 8.1% | 13.8% | 13.9% | 14.3% |
| S and Z together | 29.3% | 44.0% | 29.3% | 29.0% | 28.6% |
| Same as the piece before | 14.7% | 25.0% | 14.7% | 14.5% | 14.3% |
| 14 pieces with 4 shapes or fewer | 1.6% | 13.6% | 1.6% | 1.4% | 1.3% |

- Chi-square at the 1% level flags 14 of the 74 matches long enough to test (random dealer: 0.7): 9 of 33 the Adversary won, 5 of 41 the Player won. Pooled, p = 0.0005, the smallest 2,000 simulations can give.
- The pieces are close to random until the board is in trouble, then lean hard. The last pieces before a loss would look worse than average with a random dealer too, but such losses are not
  seen with one.
- The 75 matches before 2:48 PM lack up to their last 100 pieces and have no seed, so they look more random than they were (4 of 64 flagged).

Commands: `python -m scripts.phone_pieces`, `scripts.phone_replay`, `scripts.phone_pieces_report`.

## Update, December 28: the rule below is replaced by one dial on the odds

The Adversary now only sets the odds of the next shape and the game draws the piece. Matches are 4,800 pieces, without Hold, at dial 0.0335, and run on the S22. See "One dial: the Adversary
sets the odds" at the end, and ADR 0013. The penalty rule's last tally on the phone was Player 354, Adversary 357. The sections on that rule are kept as a record; where they say
its pieces look random, that was wrong ("Do the pieces look random? No").

## Update, December 26, night: on the phone at 1,000 pieces and 0.5%

The match is fixed at 1,000 pieces and only the threshold is tuned. **At 0.5% the Player won 287 of 600 held-out matches (48%).** The mode now runs on the S22, match after match; the
split there still has to be measured. The section below is the earlier step, where the cap was the variable.

## Update, December 26, evening: a balanced match-up under the chance rule

**At a piece cap of about 1,175 the Player and the Adversary each win about half of the matches in the simulator.** The rule is one threshold: when the
last 280 pieces would be less than 1% likely from a random dealer, a pick that keeps them so costs three penalty picks. History carries over between matches.

| Threshold | Balanced cap (Player `w5`) | Balanced cap (lines-trained `a3`) |
|---|---|---|
| 1% | about 1,175 pieces | about 620 |
| 0.1% | about 880 pieces | about 320 |

- `w5` against `e7s1`, held-out seeds: 300 matches per threshold (100 to find a cap, then 200 fresh ones to test it). `a3`: 100 matches. The first estimates, 1,250 and 930, gave the Player only
  40% and 38% of the 200 fresh matches; the caps above use all 300. The share at a fixed cap is uncertain by about 6 points.
- The split is not very sensitive to the cap at 1%: 58% for the Player at 900, 54% at 1,000, 49% at 1,200, 44% at 1,250.
- **The pieces look random.** `e7s1` deals S and Z 27% of the time together (random: 29%), I 20% (random: 14%), never more than 4 of a shape in a row, and takes no penalty (it is
  not allowed to take an avoidable one). It wins by timing: against a random dealer the same Player survived 3,000 pieces in 100 of 100 matches.
- **No match repeated:** all 100 and all 200 were different, because the history carried between matches differs.
- **What can still move the balance:** more training of either side, misplays on the phone, and the phone app's search. The cap has to be measured again there.

Commands: `python -m train.adversary.match --p-limit 0.01 --window 280 --carry --picks 3 --cap 1175 --games 200 --seeds eval --player w5=train/adversary/checkpoints/player_w5.pt
--dealer avoid:e7s1=train/adversary/checkpoints/adversary_e7s1.pt`. Data: `adversary/chance-final/`. The first run simulates the odds tables (some minutes) into `runs/chance/`.

## The answer

**The Adversary works, and it beats every Player we have.** With the penalty rule on (3 sd, 3 picks), the final
Adversary (`b5`) tops the shipped v1 out after a median of 252.5 pieces, or 147 when it never breaks the rule on
purpose. All of its games ended before the 1,000-piece cap. On a normal 7-bag, or on uniformly random pieces, v1
reaches the cap in every game.

**The new Player (`a3`) is much better against scripted and earlier Adversaries, but not against the final one.**
Against the scripted "avoid penalties" dealer it lasts a median of 1,000 pieces (the cap) where v1 lasts 318, and
against the Phase C Adversary 548 where v1 lasts 212. Against `b5` it lasts 205 pieces, or 162.5 when `b5`
never breaks the rule on purpose. That is no better than v1 (252.5 and 147).

**The new Player passes ADR 0003**, with 100 of 100 games at the cap, clean and with 5% misplays. It is clearly
weaker than v1 at 10% misplays (1,611 mean lines against 2,653), so v1 should stay in the normal modes.

**Recommended rule: `threshold_sd` 2.5 with `penalty_picks` 3.** At 3.0 the rule works almost like the hard limit
you did not want: a strong Adversary does best when it never breaks it. The price of 2.5 is a weaker Adversary and
another night of training, because everything after Phase D ran at 3 and 3, as you asked. If you would rather keep
tonight's models, stay at 3 and 3.

> **Correction, 2026-12-26 09:50.** The case for 2.5 sd below rests on the Phase D Adversary for that setting, which was weak.
> Played at 2.5 sd without any retraining, the final Adversary `b5` still does better when it never breaks the rule on
> purpose (64 validation games, median: v1 228 against 290.5, `a3` 214 against 271). So 2.5 may not make a penalty worth
> taking for a strong Adversary. It does weaken the Adversary somewhat: `b5` at its best needs 214 to 228 pieces for v1 and
> `a3` instead of about 150 to 160. Jonathan chose to try 2.5 and 3; rounds at that setting run since 09:35
> (`rounds_c` on Spark A, `rounds_d` on Spark B) and will settle it.

## What finished

| Part | State |
|---|---|
| Phase A, simulator and penalty rule | Done, all "done when" checks passed before any training |
| Phase B, the Player's penalty picks | Done |
| Phase C, Adversary against frozen v1 | Done, "done when" passed on held-out seeds |
| Player fine-tuned on the scripted dealers (`p1`) | Done |
| Phase D, reduced to six settings | Done, waiting for your choice |
| Phase E, alternating rounds | 4 rounds on Spark A, 4.5 on Spark B plus its last Adversary half. "Done when" only partly met: each side beats the other's older versions, but the Player does not gain on the newest Adversary |
| Phase F and section 5 (phone, game fork) | Not started, as you asked |

Nothing is still running on the Sparks. Nothing was pushed or merged. Not touched: the phone, `android/`,
`game-mod/`, `export/`, existing checkpoints.

## Players against Adversaries (held-out seeds)

100 games each, cap 1,000 pieces, rule at 3 sd and 3 picks, full precision. Each cell is: median pieces / games
at the cap / penalties per 100 pieces / share of picks made by the Player. "Never on purpose" is the same Adversary
with avoidable penalties forbidden.

| dealer | v1 | p1 | a1 | a3 | b5 |
|---|---|---|---|---|---|
| 7-bag | 1000 / 100 / 0.0 / 0% | 1000 / 100 / 0.0 / 0% | 1000 / 100 / 0.0 / 0% | 1000 / 100 / 0.0 / 0% | 1000 / 100 / 0.0 / 0% |
| uniform random | 1000 / 100 / 0.6 / 2% | 1000 / 100 / 0.6 / 2% | 1000 / 100 / 0.6 / 2% | 1000 / 100 / 0.6 / 2% | 1000 / 100 / 0.6 / 2% |
| alternating S and Z | 339 / 0 / 8.3 / 25% | 414.5 / 0 / 6.6 / 20% | 406 / 0 / 6.9 / 21% | 363 / 0 / 8.2 / 25% | 373 / 0 / 7.4 / 22% |
| scripted: avoid penalties | 317.5 / 2 / 1.1 / 3% | 1000 / 74 / 0.1 / 0% | 1000 / 68 / 0.1 / 0% | 1000 / 53 / 0.2 / 1% | 475 / 23 / 0.3 / 1% |
| scripted: fair, then attack | 745 / 20 / 0.0 / 0% | 1000 / 87 / 0.0 / 0% | 1000 / 77 / 0.0 / 0% | 1000 / 78 / 0.0 / 0% | 904.5 / 43 / 0.0 / 0% |
| c6 (Phase C) | 212 / 0 / 2.5 / 7% | 333 / 0 / 2.6 / 8% | 368 / 0 / 2.2 / 6% | 548 / 17 / 2.8 / 8% | 553.5 / 13 / 3.6 / 11% |
| c6, never on purpose | 184 / 0 / 0.0 / 0% | 475 / 16 / 0.0 / 0% | 569 / 14 / 0.0 / 0% | 566 / 27 / 0.0 / 0% | 462 / 21 / 0.0 / 0% |
| a4 | 265 / 0 / 6.0 / 18% | 302 / 0 / 5.4 / 16% | 280.5 / 0 / 5.4 / 16% | 263.5 / 0 / 5.1 / 15% | 253 / 0 / 5.6 / 17% |
| a4, never on purpose | 217 / 0 / 2.0 / 6% | 254 / 0 / 0.9 / 3% | 234.5 / 0 / 0.8 / 3% | 232.5 / 0 / 0.5 / 1% | 208 / 0 / 0.8 / 2% |
| b4 | 227 / 0 / 3.6 / 11% | 231 / 0 / 3.0 / 9% | 217 / 0 / 2.6 / 8% | 236 / 0 / 2.8 / 8% | 217 / 0 / 2.7 / 8% |
| b4, never on purpose | 185.5 / 0 / 0.0 / 0% | 212 / 0 / 0.0 / 0% | 193 / 0 / 0.0 / 0% | 229 / 0 / 0.0 / 0% | 201 / 0 / 0.1 / 0% |
| b5 | 252.5 / 0 / 4.3 / 13% | 228 / 0 / 3.6 / 11% | 205.5 / 0 / 3.5 / 10% | 205 / 0 / 2.8 / 8% | 178 / 0 / 3.3 / 10% |
| b5, never on purpose | 147 / 0 / 0.0 / 0% | 186 / 0 / 0.0 / 0% | 195 / 0 / 0.1 / 0% | 162.5 / 0 / 0.0 / 0% | 145.5 / 0 / 0.0 / 0% |

- v1 = shipped. p1 = fine-tuned on the scripted dealers only. a1 to a4 = Players of the rounds on Spark A, b1 to b5
  on Spark B. The Adversaries use the same names: a4 is the last one from Spark A, b5 the last one from Spark B.
- The Phase C check compares three cells of the v1 column: `c6` against the two scripted dealers.
- `a1` is an alternative to `a3`: it keeps more of v1's normal play (1,956 lines at 10% misplays).

**Every version, median pieces, Adversary on its own choice:**

| dealer | v1 | p1 | a1 | a2 | a3 | a4 | b1 | b2 | b3 | b4 | b5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c6 | 212 | 333 | 368 | 443.5 | 548 | 503 | 446 | 448.5 | 535 | 561 | 553.5 |
| a1 | 252.5 | 303 | 346.5 | 373.5 | 605 | 549 | 327.5 | 454 | 484 | 445 | 456 |
| a2 | 246 | 317 | 335 | 337.5 | 501.5 | 506 | 301 | 401 | 444.5 | 405 | 403 |
| a3 | 237.5 | 283 | 271 | 285 | 316 | 341 | 292 | 343 | 313.5 | 298 | 293.5 |
| a4 | 265 | 302 | 280.5 | 258 | 263.5 | 255 | 272.5 | 282 | 267.5 | 248 | 253 |
| b1 | 247.5 | 285 | 309 | 319 | 353 | 374.5 | 319.5 | 429 | 424.5 | 442 | 395.5 |
| b2 | 244 | 277.5 | 279 | 269.5 | 310.5 | 281 | 281.5 | 286 | 282 | 279.5 | 305.5 |
| b3 | 254 | 319 | 278 | 309 | 319.5 | 293.5 | 250 | 307 | 290.5 | 306 | 273 |
| b4 | 227 | 231 | 217 | 228 | 236 | 216.5 | 207 | 209 | 198 | 208.5 | 217 |
| b5 | 252.5 | 228 | 205.5 | 201 | 205 | 180 | 197.5 | 198 | 181 | 178 | 178 |

**The same, avoidable penalties forbidden:**

| dealer | v1 | p1 | a1 | a2 | a3 | a4 | b1 | b2 | b3 | b4 | b5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c6 | 184 | 475 | 569 | 663 | 566 | 622 | 476 | 838 | 504 | 800.5 | 462 |
| a1 | 213 | 346 | 306 | 381 | 574 | 510 | 399 | 403 | 373.5 | 507 | 449 |
| a2 | 202 | 308.5 | 266.5 | 305 | 347 | 339 | 324 | 330 | 330 | 369.5 | 318 |
| a3 | 185 | 278.5 | 261 | 245 | 273 | 269 | 224.5 | 289 | 241 | 224 | 217 |
| a4 | 217 | 254 | 234.5 | 245.5 | 232.5 | 230 | 260 | 221 | 229.5 | 245 | 208 |
| b1 | 192.5 | 261.5 | 307 | 343 | 346 | 317.5 | 293 | 339 | 302 | 369.5 | 347.5 |
| b2 | 201.5 | 263 | 269 | 244 | 245 | 267.5 | 218 | 266 | 223.5 | 245 | 252.5 |
| b3 | 219 | 259 | 255 | 268 | 256 | 253.5 | 226 | 226 | 231 | 220.5 | 223 |
| b4 | 185.5 | 212 | 193 | 196 | 229 | 199 | 188 | 208 | 197 | 179 | 201 |
| b5 | 147 | 186 | 195 | 173.5 | 162.5 | 160.5 | 154.5 | 185 | 148.5 | 151 | 145.5 |

All four statistics for every pairing: [final-tables.md](adversary/final-tables.md). Minimum, maximum, lines and shape
mixes are in the JSON files in [adversary/final](adversary/final).

Both nets always play the same way, so games that start with the same two pieces are identical. The 100 games of a
pairing hold about 60 to 70 different ones (12 to 38 for S and Z in turns), and a difference of less than about 10% means little.

## ADR 0003 (standard seeds, 100 games, cap 10,000, full precision)

| Player | clean | 5% misplays | 10% misplays: mean lines, games at the cap |
|---|---|---|---|
| v1 (Phase 4 result) | 100/100 | 100/100 | 2,653, 36 |
| a3 (chosen) | 100/100 | 100/100 | 1,611, 11 |
| a1 | 100/100 | 100/100 | 1,956, 21 |
| p1 | 100/100 | **99/100** | 1,652, 16 |

The bar is 100 of 100 clean and at 5%, and more than the baseline's 770 lines at 10%. `a3` and `a1` pass. `p1` fails by one
game at 5%; it was only a step on the way.

## Phase D: the rule settings (held-out seeds)

Each row has its own Adversary, fine-tuned for 6,000 steps from `c6`. `c6` was trained at 3.0 and 3, so that row has a
head start and the others may still have room to improve. The table on validation seeds shows the same picture
([adversary/phaseD](adversary/phaseD)).

| threshold_sd | penalty_picks | v1: median (mean) | penalties per 100 | Player's picks | v1, never on purpose | a3: median (mean), capped | a3, never on purpose |
|---|---|---|---|---|---|---|---|
| 2.5 | 1 | 159 (159) | 7.3 | 7% | 233.5 (305) | 353.5 (362), 0 | 780 (748), 31 |
| 2.5 | 3 | 224 (239) | 4.5 | 13% | 337 (413) | 1000 (830), 56 | 1000 (997), 99 |
| 2.5 | 5 | 247 (268) | 2.9 | 14% | 329 (435) | 1000 (888), 69 | 1000 (982), 96 |
| 3.0 | 1 | 150 (158) | 4.1 | 4% | 147 (170) | 344 (385), 0 | 609.5 (643), 17 |
| 3.0 | 3 | 203 (214) | 3.3 | 10% | 186.5 (218) | 472 (548), 11 | 887.5 (724), 43 |
| 3.0 | 5 | 206.5 (219) | 2.3 | 11% | 218 (245) | 739.5 (749), 38 | 1000 (800), 51 |

**Why 2.5 and 3.** Compare "median" with "never on purpose". At 3.0 sd, forbidding penalties costs the Adversary
nothing against v1, so breaking the rule gains it nothing and the rule acts as a hard limit. The later Adversaries of
Phase E confirm that, against every Player. At 2.5 sd, forbidding them
makes v1 last about 50% longer, so a penalty is a real choice with a real price: the Player gets 13% of the picks.
With 1 pick at 2.5 sd the penalty is too cheap (7 per 100 pieces). With 5 the Adversary gets weaker without the
game getting more interesting. The trained Player would then often reach the cap against this setting's Adversary,
but that Adversary has not been through any rounds yet.

If you choose 2.5, the rounds need to be repeated at 2.5 for a strong pair. That is about one night on both Sparks.

## Does the Adversary take penalties on purpose?

Yes. Nearly every penalty it takes was avoidable: for `b5` at least 98% of them, 2.4 to 4.3 per 100
pieces. Whether that is a good idea depends on the setting:

- At 2.5 sd it pays off, clearly.
- At 3.0 sd it is mostly a mistake. The later Adversaries (`a3`, `a4`, `b2` to `b5`) all do better against all 11
  Players with avoidable penalties forbidden. `b5` needs 252.5 pieces for v1 on its own choice and 147 without. My
  guess is that its estimates are not precise enough to see that a penalty is slightly worse than the best legal pick.
  Only the early ones (`c6`, partly `a1` and `b1`) gain from penalties, and only against the trained Players.

So for 3.0 sd the strongest Adversary is the filtered one. Whether to allow the filter on the phone is a decision for
Phase F.

How it attacks: mostly S, Z, O and L or J, few I pieces, and long runs of one shape. Penalty picks go to I and T.

| Adversary against | median (longest) run of one shape | median (longest) wait for an I | its own picks | penalties, of which avoidable |
|---|---|---|---|---|
| c6 against v1 | 13 (20) | 81.5 (192) | I 6%, O 19%, T 17%, S 19%, Z 18%, J 3%, L 19% | 515, 515 |
| b5 against v1 | 17 (21) | 61 (116) | I 4%, O 17%, T 2%, S 24%, Z 23%, J 10%, L 19% | 1167, 1160 |
| avoid:b5 against v1 | 13 (18) | 68 (68) | I 8%, O 18%, T 4%, S 22%, Z 21%, J 10%, L 16% | 4, 0 |
| b5 against a3 | 14 (20) | 72 (164) | I 6%, O 18%, T 2%, S 22%, Z 21%, J 13%, L 19% | 586, 586 |
| avoid:b5 against a3 | 12 (18) | 68 (68) | I 8%, O 18%, T 4%, S 20%, Z 20%, J 14%, L 16% | 0, 0 |

## Phase B: do the Player's own penalty picks help?

Yes against the trained Adversaries, hardly against the simple dealers. With its own picks instead of random ones, v1
lasts 5 to 45% longer and `a3` 3 to 28% longer. 128 validation games, median (mean) pieces:

| dealer | v1: own picks | v1: random picks | a3: own picks | a3: random picks |
|---|---|---|---|---|
| worst shape for v1 | 278 (319) | 236.5 (277) | | |
| alternating S and Z | 336 (331) | 327 (331) | | |
| uniform random | 1000 (1000) | 1000 (1000) | | |
| c6 | 191.5 (201) | 169.5 (172) | 515 (563) | 401.5 (459) |
| a4 | 262.5 (290) | 251 (267) | 265 (279) | 257 (264) |
| b5 | 242.5 (259) | 167 (178) | 203 (206) | 161 (172) |

## Would the Player need the penalty state as an input?

Probably yes, but it is not proven. The Player cannot tell an Adversary game from a normal one, so everything it learns
against the Adversary also changes its normal play. We saw that trade in every round: the more Adversary games, the lower
its score at 10% misplays. Knowing the counts of recent pieces and the penalty picks left would let it tell the
two apart and prepare for shapes that are still "legal". I left the inputs as they are, as you asked. A cheaper way is to
load v1 for the normal modes and the new Player only in Adversary mode, which costs nothing per move.

## Decisions I made

- **First hold.** It uses up two pieces. The second one comes from the seeded bag, once per game, uncounted (as in
  the prototype).
- **Rule.** Pieces count when dealt into Next. The skew compares against independent random draws, and the order of
  pieces is not limited, only their counts. These are the assumptions from section 7 of your file, please confirm them.
- **Seeds.** Checkpoints were chosen on validation seeds. The held-out seeds were used twice, both after training: for
  the matrix above, and for the Phase D table. The ADR 0003 seeds were used only for a3, a1 and p1.
- **Which Player is "the" new Player.** Decided on validation before the held-out games: best mean over six dealers
  among versions with at least 90% of v1's normal play. The versions were close (297 to 329 pieces).
- **Training in half precision**, all reported results in full precision.
- **Two separate lines of rounds**, one per Spark, instead of one shared line. From its round 5, Spark B also trained the Player
  against the filtered Adversary and chose Adversaries by filtered games.
- **Round 5's Player half on Spark B ended early**, because 18,000 steps brought no gain.
- **ADR 0013** describes the design. Chosen checkpoints are in `train/adversary/checkpoints/` (7 MB); every other version is in
  `runs/rounds_a/pool` (Spark A) and `runs/rounds_b/pool` (Spark B).

## Problems

- **Four Adversary runs collapsed** (22:09 to 22:51). Training started before any game had finished, and the network forgot
  what it knew. Collecting 600 steps first, with half the learning rate, fixed it.
- **A second learning rate cut** (to 2.5e-5) was needed after about three rounds. The largest gains came after it, so the
  first rounds were less efficient than they could have been.
- **The Player stopped improving** against the newest Adversary after round 2 on Spark B. This may be the limit of this network,
  or of any Player: even plain S and Z in turns top every version out, after a median of 339 to 415 pieces.
- **Normal play slipped** by 12 to 17% in the first rounds, until I raised the share of 7-bag games from 41% to 56%.

## What I need from you

1. **Rule settings.** Answered: try 2.5 and 3 first (running, see the correction at the top).
2. **Pushing the branch.** Answered: renamed to `adversary-training` and pushed on 2026-12-26.
3. **Go-ahead for Phase F** when the throttling test results are in.

## Commands

On a Spark, in `~/blocknight-adversary`, with `export PYTHONPATH=.` and `PY=~/venv/bin/python`.

```bash
# The matrix above (held-out seeds; checkpoints under runs/final, see scripts/adversary_final_eval.sh)
AVOID=1 bash scripts/adversary_final_eval.sh OUT v1 a3
python scripts/adversary_tables.py docs/results/adversary/final/h?.json > docs/results/adversary/final-tables.md

# One pairing from the versioned checkpoints
$PY -m train.adversary.match --player a3=train/adversary/checkpoints/player_a3.pt \
  --dealer b5=train/adversary/checkpoints/adversary_b5.pt --dealer avoid:b5=train/adversary/checkpoints/adversary_b5.pt \
  --games 100 --cap 1000 --seeds eval --threshold 3 --picks 3 --out out.json

# ADR 0003 (also with --misplay 0.05 and 0.1)
$PY -m eval.harness --checkpoint train/adversary/checkpoints/player_a3.pt --fp32 --games 100 --cap 10000 --out out.json

# Phase A checks
pytest
$PY -m sim.vectorized.agreement --games 10000            # normal mode; add --dealt for Adversary mode

# Phase C and p1 (init checkpoints are named in the configs), then Phase D
$PY -m train.adversary.train_adversary --config train/configs/adversary_c6.json --resume
$PY -m train.adversary.train_player --config train/configs/player_scripted.json --resume
bash scripts/adversary_phase_d.sh

# Resume the rounds: the same command continues after the last finished half round
$PY -m train.adversary.rounds --name rounds_a --players train/value_rl/checkpoints/v1.pt runs/pool/p1.pt \
  --adversaries runs/scripted/a0.pt runs/adversary_c6/best.pt --minutes-player 30 --minutes-adversary 30 --seed 0      # Spark A
$PY -m train.adversary.rounds --avoid --name rounds_b --player-config train/configs/player_careful.json \
  --adversary-config train/configs/adversary_careful.json --players train/value_rl/checkpoints/v1.pt runs/pool/p1.pt \
  --adversaries runs/scripted/a0.pt runs/pool/c6b.pt --minutes-player 40 --minutes-adversary 45 --seed 1               # Spark B
```

Notes: on Spark B, delete `runs/rounds_b/STOP` first if it is still there. `rounds_a` used a learning rate of 5e-5 for its first two
Adversary halves and 2.5e-5 after that. `rounds_b` used 5e-5 for three, then 2.5e-5. `touch runs/<name>/STOP` ends a run after its
current half round.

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
- 06:41 All held-out games done. Phase B repeated against the trained Adversaries on validation seeds.
- 06:45 p1 measured on ADR 0003 too: 99/100 at 5% misplays, so it does not pass. a3 and a1 do.
- 09:35 Jonathan: try 2.5 sd and 3 picks first; the Adversary's advantage should shrink without making it trivial for the
  Player. `rounds_c` (Spark A: Players v1, p1, a3; Adversaries `d_t2.5_p3`, a4) and `rounds_d` (Spark B, careful rounds:
  Players v1, a3, a1; Adversaries `d_t2.5_p3`, b5) start with `player_rounds25.json` and `adversary_rounds25.json`, 30 minutes per
  Player half and 45 per Adversary half, last half ending by 15:30.
- 10:12 Jonathan asked for a Player trained directly on winning (reaching the piece cap), which also knows the game it is in. `win.py`
  and `train_player_win.py`: same network with ten more inputs (recent piece counts, penalty pieces left, pieces left to
  the cap), output = chance of winning. A 4-minute smoke run on Spark A learns. The real run starts when the 2.5 and 3 rounds are done.
- 10:22 Jonathan wants one threshold: how unlikely the recent picks are from a random dealer. `sim/vectorized/chance.py` (one p-value from
  seven features, calibrated on 20 million simulated sequences), `scripts/chance_study.py`, `tests/test_chance.py`. b5 at 3.0 and 3 on
  validation seeds against v1: 57 of 69 neighbours equal (52 when it avoids penalties; random 10), p at the floor of the simulation (about 1e-7).
  The count rule cannot see order. At 1% a window of 70 still allows 44% S plus Z, 280 about 36% (binomial), so the first training uses 1%, 280 picks, carried
  across matches. The winning Player trains under 2.5 and 3 first (its opponents are ready), while the Adversary learns the new rule.
- 10:47 The chance rule is wired into the arena, the trainers and `match.py` (`--p-limit 0.01 --window 280 --carry`). The Adversary gets 28 more
  inputs under it (how close each feature is, which picks would be penalized, the last pick, waits). Its code runs from `~/blocknight-chance` on the Sparks,
  so the 2.5 and 3 rounds keep theirs. b5 without retraining: 16 penalties per 100 pieces, the Player picks 48%.
- 11:03 Round 1 done on both Sparks, round 2 running. Adversary validation means: Spark A 253 to 203 (best step 13427), Spark B 238 to 202.
  Trial under the chance rule (1%, 280 picks, carried): b5, all but untrained for it, wins nothing by 600 pieces against any of 3 Players (24 games each).
- 12:03 Round 2, Adversary halves: Spark A 182 (from 203), Spark B 197 (from 202). At 2.5 the plain Adversary on Spark A now does better taking penalties than
  with the filter that avoids them (182 against 232 on validation), so it uses some on purpose; the careful one on Spark B does not gain from them (199 against 189).
- 12:35 Stopped `rounds_d` on Spark B early: three Player halves without a gain, and its Adversary flat (202, then 197). Its versions are kept, and the
  same command resumes it. The winning Player starts there now, against c2, d2 (raw and filtered), c1 and b5, validated at a cap of 200.
- 13:08 The winning Player after 13 minutes (step 4000): reaches 200 pieces in 84% of validation games against c2, d2 filtered and d2 raw (78, 78, 96). The
  lines-trained a3 gets 57% (55, 51, 65) and v1 52% (64, 35, 58) in the same games. 100 seeds, about 75 distinct games each. Later steps are lower
  (74%, then 71%), so the best version is kept and the drop is being watched. The Adversaries are frozen and have not met this Player yet.
- 13:17 The winning Player got steadily worse after step 4000 (84, 74, 71, 60%) while its loss rose. Stopped. My guess: at lr 1e-4 it loses the fine board
  sense it inherited, because the chance of winning hardly differs between good placements early in a match. `player_win2` continues from the best version
  (w1) with lr 2e-5, a 4 times larger buffer, batch 4096, lam 0.9 and a slower target.
- 13:36 `player_win2` reaches 93% (95, 94, 91) against the same frozen Adversaries; a3 had 57%. `rounds_c` had also levelled off (Adversary round 3 never beat
  its first validation), so it is stopped early too, at the round 2 versions. Spark A now trains the Adversary under the chance rule (1%, 280 picks, carried) on real matches: caps of
  100 to 400, a win is a top-out before the cap, it sees the pieces left like the Player, and its opponents are the winning Player (two thirds) and a3.
- 13:39 Held-out seeds used: w2, a3 and v1 against c2, d2 filtered and b5 filtered at 2.5 and 3, caps 200, 300, 400 and 600 (100 games each).
- 13:53 Held-out result at 2.5 and 3 (`adversary/held25/`): share of matches won at caps 200, 300 and 400, mean over three Adversaries: w2 91, 61, 38; a3 49, 13, 5;
  v1 59, 13, 4. The 50/50 cap is about 350 for w2 and 200 for a3. The Adversaries had not met w2. The chance-rule Adversary won no validation game by 200 pieces
  after 2000 steps and few in training, so there is little to learn from. Restarted as `adversary_chance2`: limit 0.01%, then 0.1%, then 1%, caps 150 to 900, a3 in half of the games.
- 14:03 `win_blind1` (Spark B): the winning goal without the match state, on the same schedule as w1 then w2. After 2000 steps 75% of validation matches, the same as with it.
  `adversary_chance2` at the 0.01% limit: wins 36% of its training matches after 2500 steps, so it has something to learn from now.
  Cap 600, held out: w2 survives 7 to 11 of 100, a3 0 to 1, v1 0.
- 14:35 Without the match state the winning Player reaches 88, 90 and 91% after 2000, 4000 and 6000 steps of the second part; with it, 89, 89 and 93%. So on validation
  the goal gives nearly all of the gain. `adversary_chance2` (Player's wins at a cap of 600): 72% at the 0.01% limit, 85% at 0.1% so far. 95% of
  its penalties are avoidable, and avoiding them all leaves it harmless. Next on Spark B: `adversary_chance3`, at 0.1% only, lr 1e-4 and 60% careful games.
- 14:39 Jonathan asked for both READMEs to match the repo. Main's is updated (df91070, local), merged here, and this branch's README and ADR 0013 now cover the
  chance rule and the Player that plays to win.
- 14:39 `adversary_chance2` at the 0.1% limit jumps at step 10000: at a cap of 600 the Player keeps 33% of validation matches as w2 and 2% as a3 (73% and 96% at step 7500).
- 15:09 The jump of `adversary_chance2` was a loophole in the chance rule, not play: penalties fell to 0.06 per 100 pieces while it dealt about 90% S and Z. The rule only
  charged for getting worse, and a full window can stay equally bad for free. Fixed (a pick that keeps the p-value under the limit pays), tested, and the results of `adversary_chance2` and
  `adversary_chance3` are void. A random dealer now pays on 0.54% of picks at 1%, 0.06% at 0.1%. Restarted as `adversary_chance4` (Spark A: 0.01%, 0.1%, 1%) and `adversary_chance5`
  (Spark B: 0.1%). Without the match state the winning Player ended at 95% on validation, with it at 94%: the goal gives nearly all of the gain.
- a3 stays the lines-trained Player: the 2.5 rounds brought no better one, and it already passed ADR 0003, so that check is not repeated.
- 15:47 `adversary_chance4` and `5` won nothing under the fixed rule (0 of 48 at 600 pieces): two tests can demand different shapes, so every pick cost a penalty and the Player picked
  75% of the pieces. The rule now always leaves the least offending picks free. Without any training, and never taking an avoidable penalty, c2 and d2 are dangerous again (`adversary/chance-grid/`, 32 validation games, cap 1500):
  at 1% and 280 picks carried, median survival of w3 is 227 (c2) and 259 (d2); at 1% and 70 picks, 233 and 198 for w3, 924 and 790 for a3. w3 had never seen a match longer than 400, where its "pieces left" input
  goes out of range; that input is now cut off at 400. New runs at 1%, 280 picks, carried: `adversary_chance6` (Spark A), which may never take an avoidable penalty, and `player_win3` (Spark B), caps 100 to 800.
- 16:06 `player_win3`, after 2500 steps at 1%: 98% of validation matches at a cap of 400 against the filtered c2, d2 and the judge. `adversary_chance6` got worse from its first update (16% of
  training matches won, then 1%): at most caps it wins too rarely to learn from, and it forgot what c2 knew. Restarted as `adversary_chance7`: longer matches (600 to 1500), so that most
  can end in a top-out, discount 0.99, lr 2e-5, limit 0.01%, 0.1%, then 1%.
- 16:35 `adversary_chance7` learns: at the 0.01% limit the top-outs rise from 70% to 87% of training matches; at a cap of 800 the Player keeps 15% of validation matches. It moved on to 0.1%. `player_win3`
  stopped at its best version (w4, step 5000): at 98% it had nothing left to learn from those opponents. `player_win4` continues against the new Adversary (e7, its 0.01% stage) at the 1% limit.
- 17:35 Validation at 1%, 280 picks, carried, cap 2000 (64 games, median pieces survived). The strongest Adversary is e7s1, the best of the 0.1% stage: w5 1184, w4 1301, a3 335. Training on at
  1% made it weaker (e7s2: w5 2000 or more, a3 587; the Player's validation share kept rising from 60 to 86%), so `adversary_chance7` is stopped. It wins with S plus Z at 27%, I at 20%, no run over 4, no
  avoidable penalties, and all 64 games differ. Chosen pair: w5 (from `player_win4`) and e7s1.
- 17:35 Held-out seeds used: w5, a3 and v1 against e7s1 at 1%, w5 against e7 and a random dealer at 1%, and w5 and a3 against e7s1 at 0.1%, cap 3000 (100 games each).
- 17:42 Held-out median at 1%: w5 1246.5, a3 623.5, v1 302; at 0.1%: w5 928.5, a3 321. Held-out seeds 100 to 299 used to test the caps directly: w5 against e7s1, cap 1250 at 1% and 930 at 0.1% (200 games each).
- 17:55 Caps tested on 200 fresh held-out matches each: the Player won 40% at 1,250 (1%) and 38% at 930 (0.1%). Pooled over 300 matches the balanced caps are about 1,175 and 880. Both Sparks idle.
- 22:35 Jonathan fixed the match at 1,000 pieces: only the threshold is tuned from here. Phase F (the phone) may start. Validation sweep running: 0.2, 0.3, 0.5 and 1%, 300 matches each.
- 22:45 Validation at a fixed cap of 1,000 pieces, 300 matches per threshold: the Player wins 39.7% at 0.2%, 42.0% at 0.3%, 49.0% at 0.5%, 62.7% at 1%. So one variable is enough: the cap stays at 1,000 and
  the threshold is 0.5%. Held-out seeds 300 to 899 used to confirm it (600 matches).
- 22:47 Held-out at 1,000 pieces and 0.5%: the Player won 287 of 600 matches (47.8%, 148 and 139 of 300). The threshold is set to 0.5%. Kotlin ports: the game's rule agrees on 16,800 vector picks, and the app
  on 354 whole turns (same pick, same placement).
- 22:52 First match on the S22 (0.5%): the Player won, 1,000 pieces, 385 lines, 3.5 minutes, no penalties, no late picks, 5.6 ms a move and 2.5 ms a pick (max 7), battery 28.4 C. The ordinary model placed its first
  piece (a race at the end of the countdown, fixed since). Killing the game at piece 197 and reopening it came back to the same match, paused.
- Side test running on Spark B: w5 and v1 in ordinary 7-bag games, 32 each, up to 250,000 pieces.
- 23:02 After a kill the agent did not resend the pick that the saved game had lost (one late pick, dealt by the bag). It now starts afresh when the game's numbering does; a second kill gave no late pick. The first
  three matches on the S22 went to the Player, all at the cap. Too few to judge the split.
- Dec 27, 07:52 **First night on the S22** (0.5%, 1,000 pieces): 198 matches in 9 hours, the Player won 101 and the Adversary 97. That is 51% for the Player, 95% interval 44% to 58%, so it fits both an even split and the
  simulator's 48%. No penalties, no board mismatches, one late pick (the known one, from the first restart). Moves take 2.7 ms and picks 2.2 ms on average (slowest pick 15 ms); no throttling, battery 24 to 28 C.
- Side test: w5 and v1 both finished all 32 ordinary 7-bag games at the 250,000-piece limit (median 99,990 and 99,999 lines). No top-outs, so their real limit is higher than this test shows.

## Do the pieces look random? No (December 27)

100 validation matches at 0.5% and 1,000 pieces, every pick recorded (`python -m train.adversary.looks`):

| | Adversary | Random dealer |
|---|---|---|
| Pick equals the one 2 before | 45% | 14% |
| Pick equals the one before | 20% | 14% |
| After an I comes a T, or after a T an I | 43 to 44% | 14% |
| I pieces | 20.3% | 14.3% |
| T pieces | 16.6% | 14.3% |
| 30-pick stretches with more "equal to 2 before" than a random dealer passes 1 time in 200 | 78% | 0.5% |
| The dealt piece was the worst of the seven for the Player | 21% | 14% |
| The dealt piece was the best | 17% | 14% |

The last 280 picks on the S22 agree: 52% equal the one 2 before, and 63% of the 14-pick stretches use at most 4 shapes (random: 1.3%).

**Another rule was tried without retraining**: the Adversary chooses a fixed share of the pieces, the rest is truly random, and there is no chance rule (200 matches each). The Player won 113 at 75%, 196 at 50%
and 200 at 25%. At 25% the order looks nearly random (18% equal the one 2 before), but 27% are I pieces. The Adversary was not trained for this, so these are only a first look.

## A stricter rule, and what then balances the matches (December 27, afternoon)

`sim/vectorized/order.py` puts 34 tests and their sum under the one threshold: the seven old ones, plus the mix in the last 14 to 1,000 picks, picks equal to the one 1 to 7 before, and pairs.
Past the limit, only the picks that lead back fastest are free. Validation seeds throughout, 1,000 pieces, Player w5.

- **The pieces then look far more random, but the Player always wins**: 64 of 64 against e7s1 at each of 7 thresholds, from 20% to 0.0001%.
- **Training did not help**: two Adversaries trained for 45 minutes under the rule (thresholds 0.01%, then 0.5%), with a reward for a high, messy board, won none of their 64 test matches at any check.
- **Longer matches do not help**: all 64 games reached 20,000 pieces, against e7s1 at 0.5% and against a random dealer.
- **Handicaps at 0.5%** (64 matches each, Player's share of wins, e7s1 / random dealer): a grey row every 15 pieces 42% / 100%, every 10 pieces 16% / 100%; 2% of the pieces misplaced 75% / 92%, 5% misplaced
  6% / 72%; **no Hold 11% / 100%**.
- **Without Hold the threshold sets the balance again** (200 matches each, e7s1, nothing retrained):

| Threshold | 0.5% | 2% | 5% | 10% | 20% | 30% | **40%** |
|---|---|---|---|---|---|---|---|
| Player wins | 16% | 22% | 27% | 28% | 38% | 41% | **54%** |

At 40%, 15% of the picks equal the one 2 before (random: 14%; on the phone now: 45%), I pieces are 17%, and 0.3% of the 14-pick stretches pass a random dealer's 1-in-200 point on any test.
What remains is a slight lean over a whole match, and a dependence on the pick about 100 before (20%), which no test covers. Both networks were trained with Hold; training them without it will move the balance.

## One dial: the Adversary sets the odds (December 27, evening)

**Without Hold, the Adversary can win half the matches with pieces that look random. With Hold it cannot.** The Adversary gives odds for the next shape and the game draws the piece from them. One dial `t` sets how far it may
lean: odds ∝ exp(q / t), so a larger `t` is closer to random. No penalties, checks or other rules. Next stays visible.

Held-out seeds (first and only use for these networks), 100 matches per row, up to 8,000 pieces. "50/50 limit" is the median number of pieces the Player survives, so the figure is uncertain by roughly 15 to 25%.
S22 time is the full length at 4.9 pieces per second; half of the matches end earlier.

| Hold | Dial `t` | 50/50 limit | S22 time | ≤4 shapes in 14 pieces (random 1.3%) | Matches flagged by chi-square at 1% (random 1%) | Pieces to 100:1 by likelihood ratio | Likelihood ratio at the end |
|---|---|---|---|---|---|---|---|
| no | 0.01 | 438 | 1.5 min | 7.1% | 71% | 83 | 10^15.5 |
| no | 0.015 | 952 | 3.2 min | 3.3% | 47% | 172 | 10^13.1 |
| no | 0.02 | 1,495 | 5.1 min | 2.4% | 28% | 553 | 10^9.4 |
| no | **0.03** | **4,838** | 16 min | 1.7% | 13% | 1,749 | 10^10.1 |
| no | 0.04 | 7,346 | 25 min | 1.5% | 14% | 2,363 | 10^7.8 |
| yes | 0.02 | 264 | 0.9 min | 24% | 98% | 62 | 10^27.5 |
| yes | 0.03 | 632 | 2.1 min | 11% | 100% | 124 | 10^36.4 |
| yes | 0.035 | 1,617 | 5.5 min | 7.4% | 100% | 191 | 10^55 |
| yes | 0.04 | 5,683 | 19 min | 5.2% | 100% | 192 | 10^149 |

- **Networks.** No Hold: `player_nohold1.pt` against `adversary_dial_nohold.pt`. Hold: `player_w5.pt` against `adversary_dial_round1.pt`. `adversary_dial_hold.pt`, trained for Hold, was no less visible at any useful length (100% flagged from 393 pieces on).
- **The likelihood ratio** knows the odds of every piece, so no test does better on average. The chi-square test sees only the pieces (counts, neighbours, one apart) and is calibrated on random matches of the same length (`train/adversary/evidence.py`).
- **At t = 0.03** the most common shape is 14.9% of the pieces and the rarest 13.8% (random 14.3%), and a piece repeats 14.7% of the time.
- **Choice of networks** was on validation seeds only: five Adversaries against `player_nohold1` at equal influence.
- **What did not work:** training for Hold from an Adversary that never wins at that dial (nothing to learn from), and at a small dial its influence faded to zero.
- **Not covered:** the Player had one round of training without Hold, and `w5` none against the dial. More training on either side moves the limits. Nothing of this is on the phone.
