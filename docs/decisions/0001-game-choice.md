# ADR 0001: Game choice — Block Night 0.3.10, Zen mode

- **Status:** Accepted (provisional until the Phase 0 **[HUMAN]** screenshot step confirms rendering and controls on the S22)
- **Date:** 2026-12-12

## Context

The brief (Phase 0) asks us to pick an unmodified F-Droid falling-block game that the agent will play through the screen, forever, offline. Candidates were BlockDrop and Block Night (Blockinger was pre-excluded as unmaintained). Both sources were read at the versions F-Droid currently ships.

| | BlockDrop | Block Night |
|---|---|---|
| Package | `com.blockdrop.game` | `pt.tiago.blocknight` |
| Version read | 1.0.82 (tag `v1.0.82`, `bc38b08`) | 0.3.10 (tag `v0.3.10`, `46fc444`) |
| Stack | Flutter / Dart | Kotlin / Jetpack Compose, engine in a pure-Kotlin `core` module |
| License | MIT | MIT |
| Permissions | INTERNET, camera, Wi-Fi, location (multiplayer) | VIBRATE only, no network |

### Selection criteria (brief priority order)

| # | Criterion | BlockDrop | Block Night |
|---|---|---|---|
| 1 | Endless mode, capped / no gravity ramp | ✅ Settings → "Speed per Level" can be 0 ms, so gravity is constant at the starting speed (200–2000 ms/row). Real game over on block-out. (`lib/game/gameplay_settings.dart`, `lib/screens/settings_screen.dart:762-781`) | ✅ **Zen**: fixed speed level 1–10, never loses. A top-out clears the bottom 10 rows and play continues. (`core/.../rules/Engine.kt:262-281, 437-449, 539-546`; `ui/free/FreeScreen.kt:91`) Marathon ramps to level 15 (near-20G), so it is out. |
| 2 | Hard drop | ✅ Button (on-screen controls) and up-swipe | ✅ "Drop" button in button-pad mode, and fast down-swipe |
| 3 | Next-piece preview | 1 next + hold | **3 next** + hold in free modes (`ui/game/FreeGame.kt:41`) |
| 4 | Flat, unanimated cell rendering | Good. "Classic" style is a solid fill with a slight top highlight. 350 ms line-clear animation, 200 ms drop trail. | Good. Solid "window" blocks with a vertical gradient and a dark **mullion at the exact cell centre** (sample off-centre). Line-clear delay is 15 ticks (250 ms). |
| 5 | Simple restart after game over | One "Game Over! / Play Again" dialog | **Almost never needed in Zen.** The one exception is a hold swap into a blocked spawn, which ends the run with a "Run over" sheet; its "Try again" button restarts Zen (`ui/game/FreeGame.kt:151-166`). After an app kill, a restored match opens paused and needs one tap to resume (`ui/game/GameHost.kt:104,134-135`). |
| 6 | Readable game-logic source | Good: one 1,180-line `GameLogic` class driven by Dart `Timer`s. Rotation is a non-standard hybrid (matrix-rotated bounding boxes + trim offsets + SRS kick tables). | **Excellent**: a deterministic, tick-based (60 Hz) pure-Kotlin engine with no clock or `Random`; standard SRS; SplitMix64 7-bag; its own BFS placement finder and JVM unit tests. |

## Decision

Use **Block Night 0.3.10** (`pt.tiago.blocknight`, versionCode 13), in **Free play → Zen**, with the **Buttons** control scheme. Play at Zen speed 1 to start; the speed level is a config knob (see the rules spec).

Pinned artifact (from the GitHub release, which F-Droid reproduces and signs with the same key):

- APK: `block-night-0.3.10.apk`, 2,022,376 bytes
- APK SHA-256: `c8c5a3834a687c87ad3965921206e5e53b4c0b051cc9881a3c8f083843d38b3d`
- Signing cert SHA-256: `8ddbca687d31f93928eb4d78a0247b232383c89ed1c1d46558cc2c9cda7d33fa`
- Source: https://github.com/SyscallBrain/block-night at `46fc444392bbea4351d9595c4f31be16d879139e`

Fallback: **BlockDrop 1.0.82** with "Speed per Level" = 0, if Block Night fails on the phone (rendering or controls).

## Rationale

- **Sim parity is the project's biggest risk, and Block Night nearly removes it.** Its engine is already a deterministic simulator: a game is `(seed, rules, [(tick, command)])`. We can port it line by line, and we can also build its MIT `core` module on the JVM as an **oracle** that generates ground-truth vectors for our Python sim.
- **Zen removes the riskiest unattended path.** A normal Zen top-out never shows a game-over screen, so the restart flow is reduced to one rare case (a hold swap into a blocked spawn), which the agent can avoid by not holding near the top. A top-out shows up as a `ZenCleared` event: the bottom 10 rows vanish. We count those as "deaths" for metrics.
- **Three previews** allow deeper lookahead than the brief's one-ply baseline, if we want it later.
- **No network permission** fits the offline goal.
- Standard SRS and a standard 7-bag mean the learned policy plays by the same rules as most modern falling-block games. BlockDrop's custom rotation offsets would need extra parity work.

## Consequences

- **Episode definition differs between sim and phone.** In the sim, an episode ends at the first top-out (block-out or lock-out), which is a conservative training signal. On the phone, Zen keeps going, so the comparable metric is **lines (and pieces) between consecutive Zen clears**.
- **Board parser:** sample cells away from the centre mullion, and ignore the dashed-outline ghost piece (~8 % alpha fill). Calibrate on golden screenshots.
- **Gesture controller:** use button taps, not swipes. One tap shorter than DAS (10 ticks ≈ 167 ms by default) gives exactly one shift. Shifts during ARE are **dropped** (only rotation and hold are buffered), so wait until the new piece has spawned before shifting. See the rules spec's "Control scheme" section.
- **Screen must stay on.** Block Night does not set keep-screen-on. Mitigation for Phase 6: Developer options → "Stay awake" while charging (the phone is always on the charger), or a keep-screen-on accessibility overlay from our app.
- **Resume after relaunch:** a restored Zen match opens paused, then a 3-2-1 countdown (3 s) runs before gravity starts. The state machine must handle PAUSED and COUNTDOWN.
- **Version pinning:** Block Night is young (0.3.x). Disable auto-updates for it on the phone, and re-run parity vectors before any upgrade.

## Open items for the [HUMAN] step

- Install the pinned APK on the S22. Take screenshots of: home, free-play menu, Zen in progress (with the buttons pad on), the pause sheet, the countdown, and a Zen clear if one can be caught. Save them to `testdata/screens/`.
- Confirm the board sizing on the S22 and that the 3 next pieces are shown (the screen is taller than 640 dp, so they should be).
