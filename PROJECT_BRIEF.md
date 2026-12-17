# Project Brief: Offline Game-Playing Agent on an Old Phone

## One-line summary

Train a game-playing agent on two NVIDIA DGX Sparks. Deploy it to an old Samsung Galaxy S22, where it plays an **unmodified, off-the-shelf open-source falling-block game from F-Droid**, fully offline, unattended, indefinitely.

The phone is not controlled by the Sparks and is not networked to anything at runtime. Everything the agent needs (screen reading, decision-making, touch input) runs on the phone.

---

## Goals

1. **Autonomous play forever.** The S22, in airplane mode, plays the clone continuously, restarts after game over, and recovers from crashes without human help.
2. **Learned policy, trained on the Sparks.** A small neural policy is trained in a simulator that exactly replicates the clone's rules, then exported to run on the phone's CPU.
3. **Real-world robustness.** The agent works through the screen (pixels in, simulated touches out), handling perception errors, input latency, and timing.
4. **Measurable sim-to-real gap.** Compare agent performance in simulation against performance on the phone, and use that gap to drive retraining.
5. **Learning goals (meta).** Gain hands-on experience with RL environment design, GPU-vectorized simulation, value-based RL, model export and edge deployment, Android accessibility/input APIs, and long-running unattended systems.

## Non-goals

- Modifying the game app. A forked, instrumented clone is a possible stretch comparison, not the main path.
- Root, custom ROMs, ADB at runtime, or any network connection at runtime.
- Play Store publication. The app is sideloaded for personal use.
- Human-level reaction speed at the highest gravity levels. Choose a game mode with capped or no speed ramp.
- LLM-based play. A large model won't fit the phone's latency/memory budget. An LLM + GRPO variant is listed only as an optional side quest.

---

## Hardware and platform constraints

| Component | Details | Implications |
|---|---|---|
| Training | 2× NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB unified memory each, ARM64, DGX OS / Ubuntu 24.04, CUDA 13), linked via ConnectX-7 | One Spark is plenty for this workload; the second can run evaluation sweeps in parallel. Prefer NGC containers (e.g. `nvcr.io/nvidia/pytorch`) for ARM64 + CUDA compatibility. |
| Target phone | Samsung Galaxy S22 (SM-S901U, US model), Android 14 (API 34), Snapdragon 8 Gen 1, 8 GB RAM; display 1080×2340 at 480 dpi | Compute is not a constraint. Keep the phone in airplane mode permanently, and leave OS updates off so the API level stays fixed. Target `minSdk`/`targetSdk` 34. |
| Screen capture | `AccessibilityService.takeScreenshot()` (API 30+), rate-limited by Android to one call per 333 ms (~3 fps) | One frame per piece is enough for a placement-level agent. No consent prompt, and it survives restarts. MediaProjection is faster but re-prompts for consent after every restart, so it's unsuitable for unattended operation. |
| Touch input | `AccessibilityService.dispatchGesture()` | A whole move (rotations, shifts, hard drop) can be scheduled as one timed gesture sequence. |

---

## Architecture overview

```
┌──────────────────────── DGX Spark(s) ─────────────────────────┐
│  rules spec ──► reference sim (Python) ──► vectorized sim (GPU)  │
│                       │                         │               │
│                 test vectors (JSON)       training (RL / CEM)   │
│                       │                         │               │
│                       │                  value network (.onnx)  │
└───────────────────────┼─────────────────────────┼───────────────┘
                        ▼                         ▼
┌──────────────────── Galaxy S22 (offline) ──────────────────────┐
│  AccessibilityService app                                       │
│   screenshot ─► board parser ─► placement enumerator (Kotlin)   │
│                                   │                             │
│                          ONNX Runtime: score afterstates        │
│                                   │                             │
│                 gesture controller ─► F-Droid block game        │
│   state machine (playing / game over / menu / unknown)          │
│   watchdog · local stats + logs                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Decision model: placement-level, afterstate value

- At each new piece, enumerate every legal final resting placement (rotation × column, plus "swap with hold" if the clone supports hold): roughly 30–80 candidates.
- For each candidate, compute the resulting board (after line clears).
- A small CNN scores each resulting board ("afterstate value"). Pick the argmax of `immediate_reward + V(afterstate)`.
- Optional: one-ply lookahead using the visible preview piece (~1,000 evaluations per decision). This should still be fast on the phone's CPU.
- The neural net never deals with timing or low-level inputs. The on-phone controller turns the chosen placement into gestures.

### Consequence: game logic lives in two languages

Placement enumeration and line clearing must run on the phone (Kotlin) as well as in the simulator (Python). Keep the on-phone port minimal, and enforce parity with **shared JSON test vectors** generated by the Python reference simulator.

---

## Candidate games (Phase 0 decides)

| Clone | Notes |
|---|---|
| **BlockDrop** (`com.blockdrop.game`, MIT, Flutter) | Hold, next-piece preview; hard drop is a double tap on mobile. Check whether gravity ramps without limit. |
| **Block Night** (`pt.tiago.blocknight`) | Offline; has Marathon and Zen modes. Zen may avoid the speed ramp. Check controls and rendering. |
| Blockinger (`org.blockinger.game`) | Unmaintained since 2014. Avoid unless the others fail. |

Selection criteria, in priority order:

1. An endless mode with capped or no gravity increase.
2. Hard drop.
3. Next-piece preview.
4. Flat, unanimated cell rendering (easy to parse).
5. Simple restart flow after game over.
6. Readable game-logic source.

---

## Phased plan

Each phase ends with a concrete, testable deliverable. Steps that require the physical phone are marked **[HUMAN]**.

### Phase 0: Pick the clone and write the rules spec

- Read the source of the candidate clones. Choose one and pin the exact APK version and SHA-256.
- Write `docs/rules-spec.md`, extracted from the source and covering:
  - Playfield dimensions, including hidden rows
  - Spawn position and orientation
  - Rotation system and wall kicks
  - Randomizer (7-bag vs. uniform)
  - Preview count; hold rules
  - Gravity per level and level progression
  - Soft/hard drop behavior; lock delay
  - Line-clear scoring
  - Game-over condition
  - Control scheme (taps, buttons, swipes, double taps)
  - Screen layout of board, preview, score, and restart button
- Record the decision in `docs/decisions/0001-game-choice.md`.
- **[HUMAN]** Install the APK on the S22, take reference screenshots of each game state (playing, paused, game over, menu), and add them to `testdata/screens/`.

**Done when:** the spec covers every item above, with source file/line references.

### Phase 1: Simulator

- `sim/reference/`: a pure-Python, readable implementation of the spec. This is the source of truth.
- Placement enumeration for the current piece (and hold), producing afterstate boards and line-clear counts.
- `sim/vectorized/`: a batched GPU implementation (PyTorch or JAX; decide in an ADR) that runs thousands of games in parallel.
- Generate `testdata/vectors/*.json`: board, piece, legal placements, and resulting boards. These are used by Python tests and later by Kotlin tests.

**Done when:**

- Reference and vectorized sims agree on 10,000+ random seeded games.
- Test vectors cover all 7 pieces × all rotations, plus edge cases (wall kicks, T-spins if relevant, top-out).
- Throughput is measured and recorded. Initial target: ≥1M afterstate evaluations/sec on one Spark; revise after measuring.

### Phase 2: Baseline agent (no neural net)

- Hand-crafted board features (holes, aggregate height, bumpiness, row/column transitions, wells) with a linear evaluator.
- Tune weights with the cross-entropy method on the vectorized sim.
- Evaluation harness `eval/`: fixed seed set, reports mean/median lines per game, pieces per game, and survival curves.

**Done when:** the baseline reliably clears ≥1,000 lines per game at the clone's chosen mode settings (initial target; raise if it's easy). This is the bar the learned agent must beat.

### Phase 3: Learned agent

- Afterstate value CNN (input: 10×20 binary board, plus optional one-hot preview pieces; output: scalar). Keep it small, under ~2 MB exported.
- Train with TD-style value learning on afterstates (or another RL method; record the choice in an ADR). Self-play on the vectorized sim.
- **Robustness training:** inject noise matching the real phone, including:
  - Occasional misread cells
  - Dropped or extra inputs
  - Placements that land one column off
- Track experiments: configs in `train/configs/`, results logged locally (W&B optional).

**Done when:**

- The learned agent beats the Phase 2 baseline on the eval seed set, both with and without noise injection.
- The checkpoint is versioned.

### Phase 4: Export

- Export to ONNX with an opset supported by ONNX Runtime Android. Alternative: LiteRT/TFLite; decide in an ADR.
- Parity test: ONNX output matches PyTorch/JAX output within tolerance on test vectors.

**Done when:** the `.onnx` file is under ~2 MB, parity passes, and batched inference over 80 afterstates runs in under 10 ms on a desktop CPU (the phone should be in the same ballpark).

### Phase 5: Android app (Kotlin)

Components:

- **AccessibilityService** with `canTakeScreenshot` and `canPerformGestures`.
- **Board parser:** one-time calibration (grid origin, cell size, preview location) stored in app storage. Sample cell centers into a 10×20 grid and classify preview pieces. Pure function, unit-tested against `testdata/screens/` on the JVM, no device needed.
- **Placement enumerator:** a Kotlin port of the minimal rules, passing all shared JSON test vectors.
- **Policy:** ONNX Runtime Android, CPU execution.
- **Gesture controller:** maps a chosen placement to a timed gesture sequence for the clone's control scheme.
- **State machine:** PLAYING / PIECE_LANDING / GAME_OVER / MENU / UNKNOWN. Handles restart and backs off on UNKNOWN.
- **Watchdog:** relaunches the game via intent if it isn't in the foreground. Exits gracefully if calibration fails.
- **Local logging:** rotating log files plus a stats file (games, lines, pieces, parse failures, recoveries).

Manifest constraint: **no `INTERNET` permission.** This enforces "offline" at the OS level.

**Done when:**

- All JVM unit tests pass (parser on golden screenshots, enumerator on vectors, controller on mocked gestures).
- **[HUMAN]** The app installs via ADB during development, plays a full game on the S22, and restarts on its own.

### Phase 6: Integration, sim-to-real gap, soak test

- **[HUMAN]** Measure real-phone performance against the simulator: lines/game, parse error rate, input failure rate, seconds/piece.
- Feed the measured error rates back into Phase 3 noise injection and retrain if the gap is large.
- Hardening for "forever":
  - Battery: Samsung "Protect battery" on (85% cap), to prevent swelling from constant charging.
  - Background killing: app battery usage set to Unrestricted, and the app excluded from sleeping apps.
  - Burn-in: minimum brightness, dark theme if the clone supports it. Accept some OLED burn-in over months.
  - Airplane mode permanently.
- Soak tests: 24 hours, then 7 days, with zero human interventions.

**Done when:** 7 days unattended in airplane mode, with the stats file showing continuous play and automatic recovery.

### Phase 7: Stretch ideas (optional)

- A forked, instrumented clone that exposes board state directly, compared with the vision-based agent.
- MediaProjection fast-capture path, for faster play when supervised.
- On-phone stats overlay (lifetime lines, best game).
- Side quest: an LLM agent trained with GRPO on the same simulator (following Unsloth's DGX Spark RL tutorial pattern), distilled into the small value network.

---

## Expected performance (rough estimates; replace with measurements)

| Metric | Estimate |
|---|---|
| Decision loop per piece on phone | 0.5–1.0 s (dominated by the 333 ms screenshot floor + gesture execution) |
| Pieces per hour | ~3,600–7,200 |
| Lines per hour | ~1,400–2,900 (≈0.4 lines/piece) |
| Model size | < 2 MB |
| Inference per decision | < 10 ms (CPU, batched afterstates) |

---

## Suggested repo layout

```
blocknight-agent/
├── PROJECT_BRIEF.md          # this file
├── README.md
├── docs/
│   ├── rules-spec.md
│   ├── calibration.md
│   └── decisions/            # ADRs: 0001-game-choice.md, ...
├── sim/
│   ├── reference/            # pure-Python rules (source of truth)
│   └── vectorized/           # batched GPU sim
├── train/
│   ├── baseline_cem/
│   ├── value_rl/
│   └── configs/
├── eval/
├── export/                   # ONNX export + parity tests
├── testdata/
│   ├── vectors/              # shared JSON rule test vectors (Python ↔ Kotlin)
│   └── screens/              # golden screenshots from the S22
├── android/                  # Kotlin app (Gradle)
└── scripts/
```

## Tech stack

- **Python 3.12**, `uv` for environments, `pytest`.
- **PyTorch** (NGC container on Spark) or **JAX**: decide in an ADR during Phase 1.
- **ONNX** + **ONNX Runtime Android**.
- **Kotlin**, Android Gradle Plugin, JUnit; `compileSdk`/`targetSdk` 34.
- ~~**Docker** on the Sparks for reproducible training environments.~~ Superseded: training runs in a per-user Python venv, because the training account deliberately has no Docker access (ADR 0002).

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Simulator doesn't match the clone's real rules | Derive the spec from source; use golden screenshots and real-phone measurement in Phase 6 |
| Gravity outpaces the 3 fps loop | Use an endless/Zen mode with capped speed; hard drop on every piece |
| Screen parsing errors (animations, effects) | Prefer a flat-rendering clone; sample only cell centers; confirm the board across two frames before acting |
| Gesture timing quirks (e.g. double-tap windows) | Measure in Phase 5; make timings configurable; verify placement from the next frame |
| Samsung kills the service | Unrestricted battery setting; watchdog; accessibility services restart on their own |
| Hardware degradation over months | Battery charge cap, low brightness; treat the phone as expendable |
| Python/Kotlin rule drift | Shared JSON vectors are the contract; both test suites must pass in CI |

## Working agreements for Claude Code

- Work phase by phase. Don't start a phase until the previous phase's "done when" criteria pass.
- The rules spec and the reference simulator are the source of truth; everything else is tested against them.
- Record non-obvious choices as short ADRs in `docs/decisions/`.
- Write tests alongside code, especially for the rules, the enumerator, the parser, and export parity.
- Anything needing the physical phone is a **[HUMAN]** step: stop, explain exactly what's needed, and wait.
- Training jobs run on the Sparks. Keep training scripts runnable headless (in a user venv; see ADR 0002), with configs checked in.
- Keep commits small and messages descriptive.

## First tasks

1. Scaffold the repo layout above, with `README.md`, `uv` project setup, and `pytest` running.
2. Phase 0: fetch and read the BlockDrop and Block Night sources. Produce a comparison against the selection criteria and draft `docs/decisions/0001-game-choice.md`.
3. Draft `docs/rules-spec.md` for the chosen clone, with source references.
