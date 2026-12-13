# Rules spec: Block Night 0.3.10, Zen mode

The source of truth for `sim/reference/`. Everything here comes from the Block Night source at tag `v0.3.10`, commit `46fc444392bbea4351d9595c4f31be16d879139e` (see [ADR 0001](decisions/0001-game-choice.md)).

**Path abbreviations:**
- `core/` = `core/src/main/kotlin/pt/tiago/blocknight/core/`
- `app/` = `app/src/main/java/pt/tiago/blocknight/`

References are `file:line` at that commit.

The engine is deterministic and runs in 60 Hz ticks. A game is fully defined by `(Rules, seed, [(tick, commands)])`. There is no clock and no `Random` inside the engine (`core/rules/Engine.kt:22-29`). Our reference sim mirrors that design.

---

## 1. Playfield

- **10 columns × 40 rows.** `y = 0` is the **bottom** row and y grows **upward**. Index = `y * 10 + x` (`core/model/Board.kt:3-7, 55-58`).
- **Visible rows: `y = 0..19`.** Rows `20..39` are an invisible buffer (`Board.kt:57-58`).
- Cell values: `0` empty, `1..7` minos by piece code (I=1, O=2, T=3, S=4, Z=5, J=6, L=7), and `8..10` special cells (garbage, concrete, target) that only appear in the campaign (`Board.kt:69-78`, `core/model/Piece.kt:4-5`). **Zen boards only ever contain 0–7.**
- Collision: a cell is blocked if it is outside `0 ≤ x < 10, 0 ≤ y < 40`, or occupied (`core/rules/Engine.kt:247-258`).

> Screen orientation: screen row `r` (0 = top of the visible well) is board row `y = 19 - r` (`app/ui/game/BoardCanvas.kt:82-87`).

## 2. Pieces, spawn position, and orientation

Pieces use SRS shapes. Coordinates are offsets from the bottom-left origin of the piece's bounding box, with y up (`core/model/Piece.kt:12-73`).

- **T, S, Z, J, L:** a 3×3 box. The spawn state (rot 0) has the flat side on box row `y = 1`. Each clockwise rotation maps a cell `(x, y)` to `(y, 2 - x)`, about the box centre (1, 1) (`Piece.kt:17-24, 51-57`).

  | Piece | rot 0 (top row first) |
  |---|---|
  | T | `.X.` / `XXX` / `...` |
  | S | `.XX` / `XX.` / `...` |
  | Z | `XX.` / `.XX` / `...` |
  | J | `X..` / `XXX` / `...` |
  | L | `..X` / `XXX` / `...` |

- **I:** a 4×4 box with explicit states (`Piece.kt:59-65`):
  - rot 0: `(0,1)(1,1)(2,1)(3,1)`
  - rot 1: `(2,0)(2,1)(2,2)(2,3)`
  - rot 2: `(0,2)(1,2)(2,2)(3,2)`
  - rot 3: `(1,0)(1,1)(1,2)(1,3)`
- **O:** `(0,0)(1,0)(0,1)(1,1)` in every state. O never rotates (`Piece.kt:31, 38`; `Engine.kt:230`).
- **Spawn origin** (`Piece.kt:70-73`): `x0 = 4` for O, else `3`. `y0 = 20` for O, else `19`. This puts the flat row (or the I's row) at `y = 20`, just above the visible well, in columns 3–5 (I: 3–6, O: 4–5).
- **On spawn** (`Engine.kt:283-316`):
  1. Apply any buffered IRS rotation (see §8). Each step uses normal SRS kicks.
  2. **Move the piece down 1 row if that cell is free**, so pieces normally appear with their flat row at `y = 19`, the top visible row.
  3. Reset the lock timer, reset counter, gravity accumulator, and `lowestY`.
  4. If a buffered hold is pending, perform it now.

## 3. Rotation system and wall kicks

Standard SRS (`Piece.kt:75-114`, `Engine.kt:228-238`). States are 0 = spawn, 1 = R (CW), 2 = 180°, 3 = L. A rotation tries each `(dx, dy)` kick test in order (with **dy up**) and takes the first one with no collision. If all fail, the rotation does nothing. 180° rotation is not available as a command.

**JLSTZ kicks:**

| Transition | Tests |
|---|---|
| 0→1, 2→1 | (0,0) (−1,0) (−1,+1) (0,−2) (−1,−2) |
| 1→0, 1→2 | (0,0) (+1,0) (+1,−1) (0,+2) (+1,+2) |
| 2→3, 0→3 | (0,0) (+1,0) (+1,+1) (0,−2) (+1,−2) |
| 3→2, 3→0 | (0,0) (−1,0) (−1,−1) (0,+2) (−1,+2) |

**I kicks:**

| Transition | Tests |
|---|---|
| 0→1 | (0,0) (−2,0) (+1,0) (−2,−1) (+1,+2) |
| 1→0 | (0,0) (+2,0) (−1,0) (+2,+1) (−1,−2) |
| 1→2 | (0,0) (−1,0) (+2,0) (−1,+2) (+2,−1) |
| 2→1 | (0,0) (+1,0) (−2,0) (+1,−2) (−2,+1) |
| 2→3 | (0,0) (+2,0) (−1,0) (+2,+1) (−1,−2) |
| 3→2 | (0,0) (−2,0) (+1,0) (−2,−1) (+1,+2) |
| 3→0 | (0,0) (+1,0) (−2,0) (+1,−2) (−2,+1) |
| 0→3 | (0,0) (−1,0) (+2,0) (−1,+2) (+2,−1) |

The engine records the index of the kick test that succeeded (`lastKick`, 0–4). T-spin detection uses it (§10).

## 4. Randomizer

A **seeded 7-bag** using SplitMix64 (`core/random/BagRandomizer.kt:6-31`, `core/random/SplitMix64.kt:3-36`). In Zen the opening queue is empty, so:

```
piece(i) = bagPermutation(seed, i / 7)[i % 7]
bagPermutation(seed, b):
    rng = SplitMix64(mix(seed + b * GOLDEN_GAMMA))    # 64-bit wrapping arithmetic
    order = [I, O, T, S, Z, J, L]
    for i in 6 down to 1: j = rng.nextBounded(i + 1); swap(order[i], order[j])   # Fisher–Yates
```

- `nextLong`: `state += 0x9E3779B97F4A7C15`, then `z ^= z >>> 30; z *= 0xBF58476D1CE4E5B9; z ^= z >>> 27; z *= 0x94D049BB133111EB; return z ^ (z >>> 31)`. Arithmetic is signed 64-bit with wraparound.
- `mix(v)` = `SplitMix64(v).nextLong()`.
- `nextBounded(b)`: rejection sampling. `r = nextLong() >>> 1`; accept if `r < (Long.MAX / b) * b`; return `r % b`.
- The app picks the seed with `java.util.Random().nextLong()` per run (`app/ui/game/FreeGame.kt:59`). The agent cannot know the seed; it only sees the preview.

Because `piece(i)` is a pure function of `(seed, i)`, the Python port can be checked bit-for-bit against the Kotlin engine.

## 5. Preview and hold

- **Preview: 3 next pieces** in free modes (`app/ui/game/FreeGame.kt:41`). They are `piece(nextIndex) .. piece(nextIndex + 2)`. Screens shorter than 640 dp show at most 3 (`app/game/GameLayout.kt:50-52`), so the S22 shows all 3.
- **Hold: enabled** (`FreeGame.kt:42`). Once per piece: `holdUsed` is set on hold and cleared when a piece locks (`Engine.kt:325-335, 422`).
  - **Empty hold slot:** the current piece type goes to hold, and the next queue piece spawns (normal spawn, §2).
  - **Occupied slot:** swap. The held type spawns at its spawn origin in rot 0, through the same spawn routine (IRS + drop 1). If that spawn position is blocked, the game is lost by block-out (`Engine.kt:333`). In Zen this path does **not** do the 10-row clear, so a hold can end a Zen game. Our agent should avoid holding near the top.
  - A rejected hold (already used) is a no-op.

## 6. Gravity and level progression

- Gravity is fixed-point: `gravityAcc += perTick(level) × (20 if softDrop else 1)` each tick, and the piece falls one row per `65536` (`core/rules/Engine.kt:162-184`, `core/rules/GravityTable.kt:8-20`). If the piece is blocked, the accumulator is clamped to `65536`. Reaching a new lowest `y` resets the lock timer and the lock-reset counter.
- **Zen: the level is fixed at the chosen speed (1–10)** and never changes (`core/model/State.kt:119-121`; `app/ui/free/FreeScreen.kt:91`). Marathon ramps by 1 level per 10 lines, up to 15. **Not used.**

  | Speed | perTick | ≈ s/row | ≈ rows/s |
  |---|---|---|---|
  | 1 | 1092 | 1.00 | 1.0 |
  | 2 | 1377 | 0.79 | 1.3 |
  | 3 | 1768 | 0.62 | 1.6 |
  | 4 | 2311 | 0.47 | 2.1 |
  | 5 | 3075 | 0.36 | 2.8 |
  | 6 | 4169 | 0.26 | 3.8 |
  | 7 | 5759 | 0.19 | 5.3 |
  | 8 | 8107 | 0.14 | 7.4 |
  | 9 | 11634 | 0.09 | 10.7 |
  | 10 | 17026 | 0.06 | 15.6 |

- **Chosen setting: speed 1.** At 1 row/s, a piece needs ~18 s to fall from spawn to the floor, which is far more than the ~1 s decision loop. The placement-level agent hard-drops every piece, so gravity only matters for the few rows a piece falls before the gesture lands. The controller should still assume a piece may be 1–2 rows lower than at spawn.

## 7. Soft drop, hard drop, and lock delay

- **Soft drop** is a held state (`SOFT_DROP_START` / `_STOP`) that multiplies gravity by 20. It scores +1 per row (`Engine.kt:124-125, 166, 175`). **Not used by the agent.**
- **Hard drop** moves the piece straight down to rest, scores +2 per row, then **locks immediately in the same tick**. Any later commands in that tick are discarded (`Engine.kt:127-130, 207-226`).
- **Sonic drop** exists in the engine but no control sends it in the app.
- **Lock delay: 30 ticks (0.5 s)** while grounded. A successful shift or rotation while grounded resets the timer and increments `resets`. At `resets ≥ 15`, the piece locks on the next grounded tick. Reaching a new lowest row resets both (`Engine.kt:31-32, 143-153, 182, 200-205`).
- **ARE (spawn delay): 6 ticks** after every lock, **+15 ticks** if lines cleared (21 ticks = 350 ms total) (`Engine.kt:33-34, 416`).

## 8. Command processing per tick

Every command queued since the last tick is applied **in order within one tick** (`app/game/GameSession.kt:104-113`; `core/rules/Engine.kt:98-154`):

- **Active piece present:** shifts, rotations, soft-drop toggles, hard drop, and hold are applied in sequence. Then gravity, then the lock-timer check.
- **No active piece (during ARE):** rotations accumulate as `bufferedRotation` (IRS), hold sets `bufferedHold`, and soft-drop toggles apply. **Shifts and hard drops are discarded.**
- The session runs at most 5 ticks per display frame and does not catch up after a stall (`GameSession.kt:89-98, 124-127`). Real-world timing can therefore slip, but rules never change.

## 9. Line clears and scoring

- On lock, the piece's cells are written to the board. Then **every full row in `0..39`** is removed, and the rows above it shift down (`Engine.kt:346-375, 527-537`).
- Scoring is not needed for the agent, but is recorded for completeness (`Engine.kt:377-411, 469-478, 573-576`):
  - Base points × level: single 100, double 300, triple 500, quad 800.
  - T-spin (full) 0–3 lines: 400 / 800 / 1200 / 1600. Mini: 100 / 200 / 400.
  - Back-to-back (quad or spin with lines, after a previous one) gives ×1.5.
  - Combo bonus is `50 × combo × level` (combo starts at 0 on the second consecutive clear).
  - Perfect clear bonus × level: 800 / 1200 / 1800 / 2000 (+3200 for a B2B quad PC).
  - Plus soft drop +1/row and hard drop +2/row.
- **Agent reward:** we use **lines cleared**, not score (the brief's metric is lines/game).

## 10. T-spins

T only, and only if the last successful action was a rotation (`Engine.kt:480-502`).
1. Count the 4 diagonal corners of the T centre `(x+1, y+1)` that are occupied. Out of bounds counts as occupied, except above the top.
2. With ≥3 occupied corners, it is a **full** spin if both "front" corners (on the side the T points to) are occupied, or if the kick used was test index 4. Otherwise it is a **mini**.

T-spins only affect scoring, so they are not needed for line-based training. The reference sim still records them, so parity vectors cover them.

## 11. Game over (and Zen's exception)

- **Block-out:** the spawn position is blocked (`Engine.kt:262-281`).
- **Lock-out:** a piece locks with **all four cells at `y ≥ 20`** (`Engine.kt:353, 450`).
- **Zen never ends on either one** (`Engine.kt:274-277, 437-439, 449, 539-546`):
  - On lock-out, after line clears, the **bottom 10 rows (`y = 0..9`) are removed**. Everything above shifts down 10, `zenClears` increments, and play continues.
  - On block-out, the same 10-row removal is applied and the spawn retried with the same piece, up to 4 times.
  - The exception is the hold-swap block-out in §5, which is a real loss even in Zen.
- **Sim convention (ADR 0001):** a training/eval episode **ends at the first top-out** (the first event that would trigger a Zen clear, or a hold block-out). On the phone, we count lines and pieces between `ZenCleared` events, detected as a sudden drop of the stack by 10 rows.

## 12. Control scheme (Buttons mode)

Settings → Controls → **Buttons** shows a two-row pad below the board (`app/ui/game/ButtonPad.kt:46-73`; placed by `app/ui/game/GameHost.kt:197, 269`):

- **Top row** (5 equal keys, left-handed reverses the order): `←` `→` `↓` (soft drop, held) `⟲` (CCW) `⟳` (CW).
- **Bottom row:** `Hold` (weight 2) and `⤓ Drop` (weight 3). Keys are 48 dp tall, with a 6 dp gap (`ButtonPad.kt:107`).
- A key emits its command **on pointer-down**. `←`/`→` auto-repeat after **DAS = 10 ticks (167 ms)**, then every **ARR = 2 ticks (33 ms)**, while held (defaults: `core/progress/Profile.kt:137-139`; repeat loop: `ButtonPad.kt:117-131`). **A tap shorter than ~150 ms produces exactly one shift.**
- **Planned gesture sequence per placement:** wait for spawn, then tap `[hold]`, then rotations (`⟳` ×1 / ×2, or `⟲` ×1), then `←`/`→` × n, then `⤓ Drop`. Taps ≥ 1 tick apart are safest. Order within one tick is preserved anyway (§8), so the sequence can be compressed once it has been measured.
- **Gesture mode** (the alternative) uses taps on the board half for rotation, drags for shifts, and fast swipes for drop and hold (`app/game/GestureMapper.kt:12-121`). It is **not used**, because it is less predictable to drive than buttons.
- **No double taps** are used anywhere: not in Buttons mode, and not in gesture mode (one tap rotates; `GestureMapper.kt:95-98`).

## 13. Screen layout

Computed from `app/game/GameLayout.kt` and `app/ui/game/GameHost.kt`, and checked against the S22 goldens in `testdata/screens/` (1080×2340 px):

- Top to bottom: **HUD** (`GameHost.kt:197-202, 357-366`), then the **board row** (`GameHost.kt:250`), then the **button pad** (`GameHost.kt:269`).
- **HUD:** pause button (top left), title "Zen" and subtitle "Speed N" (centre; `FreeGame.kt:124-128`), and a counter (top right) plus "Pieces N" below the title. **Zen shows lines, not score.** Score is only visible in Marathon's HUD (`FreeGame.kt:131-135`) and on the result sheet. The agent does not need either: it counts lines itself.
- **Measured on the S22 (Buttons mode):** board frame ≈ x 78–828, y 357–1838, so cells are ~73 px. Hold box ≈ x 850–1002, y 357–528; Next box ≈ y 549–882. Pad top row ≈ y 1868–2008 (5 keys), bottom row ≈ y 2030–2170 (Hold ≈ x 20–426, Drop ≈ x 448–1060). In **gesture** mode the board is wider (frame ≈ x 22–884), so calibrate with Buttons on.
- **Board row:** a framed 10 × 20 well (4 dp frame) with a 6 dp gap and a **52 dp side column** on the right (left in left-handed mode). The side column holds **Hold**, then **Next ×3**, then stats.
- Board cell size = `floor(min((areaW − 70 dp) / 10, (areaH − 8 dp) / 20))` whole pixels (`GameLayout.kt:30-34`).
- Mini pieces (hold and next) are drawn in a 4 × 2 mini-cell box. The cell size is 11 dp for hold and the first next piece, and 9.5 dp for later ones (`GameLayout.kt:22-24, 56-85`).
- **Cell rendering:** a rounded rectangle with a vertical gradient, a darker 2 dp inner border, and a **dark vertical mullion through the centre** (`BoardCanvas.kt:133-155`). Sample at about (0.3, 0.5) of the cell, not the centre.
- **Ghost piece:** a dashed outline with ~8 % fill (`BoardCanvas.kt:60, 112-123`). It must be classified as empty.
- **Danger tint:** shown when any cell is at `y ≥ 16` (`GameLayout.kt:87-95`). On the device this is a **red board frame**, not a fill (`testdata/screens/zen_danger_before_clear.png`).
- **Zen clear on the device:** there is no animation, and the HUD line counter does not change. The bottom 10 rows simply disappear between frames (`testdata/screens/zen_after_clear.png`).
- **Overlays:**
  - 3-2-1 countdown (3 s) on new and resumed games (`GameSession.kt:48-66, 127`).
  - **Pause sheet:** Resume / **Restart** / Save and exit (`GameHost.kt:288-313, 555-568`). Back, the pause button, or leaving the app opens it (`GameHost.kt:188`). Restart asks for confirmation first.
  - A restored match opens **paused** (`GameHost.kt:104, 134-135`).
  - **Result sheet ("Run over"), the only game-over screen:** title, then score / lines / pieces, then **"Try again"** (primary; restarts the mode) and **"Free play"** (exit) (`FreeGame.kt:151-166`; `GameHost.kt:590-618`; strings `free_over`, `result_retry`). In Zen this appears **only** after the hold-swap block-out (§5, §11). A normal top-out never shows it. **This is the restart button** the state machine needs (`testdata/screens/run_over_result_sheet.png`). On the S22, "Try again" is at ≈ y 1830–1995 and "Free play" at ≈ y 2030–2170. That is **exactly where the Drop key is**, so a Drop tap queued just after a game ends exits to the menu. The controller must confirm the PLAYING state before every tap.
  - **Accessibility text is available:** `uiautomator dump` exposes every on-screen string ("Run over", "Paused", "Resume", "Try again", the pad labels "⤓ Drop" etc., and HUD values like the piece and line counts) with bounds. The AccessibilityService can read the window's node tree to detect screen states and find buttons without pixel parsing. Pixels are only needed for the board and the preview.

## 14. Items to confirm on the device ([HUMAN])

- [x] Pixel geometry of the board, side column, and pad on the S22 (§13, approximate; exact calibration happens in Phase 5).
- [x] Appearance of a Zen clear, the countdown, and the pause sheet (goldens in `testdata/screens/`).
- [x] Appearance of the "Run over" result sheet (`run_over_result_sheet.png`).
- [ ] That one 50–100 ms `dispatchGesture` tap on a pad key gives exactly one command (Phase 5).
