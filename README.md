# blocknight-agent

A game-playing agent that runs entirely on an Android phone. It was trained on two NVIDIA DGX Sparks and
deployed to an offline Samsung Galaxy S22, where it plays an unmodified open-source falling-block game,
[Block Night](docs/decisions/0001-game-choice.md) (MIT), by reading the screen and tapping the on-screen
buttons through an Android AccessibilityService. The phone has no network connection while it plays, and
the app has no INTERNET permission.

<p align="center"><img src="docs/results/marquee-board-blocknight-agent.gif" alt="The agent spelling BLOCKNIGHT-AGENT in the gaps of its stack on Marquee Board, shown sideways" width="640"></p>

*The agent playing Marquee Board, a game mode in [our fork of Block Night](https://github.com/jarquet/block-night)
([ADR 0011](docs/decisions/0011-marquee-board.md)). It leaves gaps in its stack that spell "BLOCKNIGHT-AGENT."
Turn the phone on its side to read it, and the message scrolls by as the game removes the bottom rows. This is
7 minutes on the Galaxy S22, sped up to 20 seconds.*

[PROJECT_BRIEF.md](PROJECT_BRIEF.md) is the original plan. Decisions are recorded as short ADRs in
[docs/decisions/](docs/decisions/), and measured results in [docs/results/](docs/results/).

## How it works

1. **Rules spec and simulator.** The game's rules were written down from its source
   ([docs/rules-spec.md](docs/rules-spec.md)) and reimplemented as a pure-Python reference simulator
   (`sim/reference/`) and a batched GPU simulator (`sim/vectorized/`). The game's own engine, built on the
   JVM (`tools/oracle/`), generates ground-truth games, and both simulators match it exactly.
2. **Baseline.** A hand-feature heuristic tuned with the cross-entropy method (`train/baseline_cem/`).
3. **Learned agent.** A small convolutional value network (215k parameters) scores every possible placement
   of the current piece (and of the held piece), given the next piece and the hold slot, trained by
   temporal-difference learning with simulated input noise (`train/value_rl/`, ADR 0004).
4. **Export.** The network is exported to ONNX (0.88 MB) and checked for parity with PyTorch (`export/`).
5. **Android app** (`android/`). A plain-Kotlin core ports the rules and the placement search, reads the
   board from screenshots, and runs the network with ONNX Runtime on the CPU. A thin AccessibilityService
   takes the screenshots and performs the taps. See [android/README.md](android/README.md).
6. **Fast modes** (ADR 0007). With screen recording allowed, the agent reads live frames instead of
   screenshots. Optionally, a ~100-line patch to the game (`game-mod/`) adds a local API that reports the
   board on every spawn and takes the agent's moves through the game's own input path; that build installs
   beside the normal one.

Python and Kotlin share JSON test vectors (`testdata/vectors/`), so both implementations are checked
against the same rules, placements, network outputs and move choices.

## Results

Evaluation: 100 fixed seeds, Zen mode, capped at 10,000 pieces per game, with simulated misplays
(ADR 0003; details in [docs/results/phase3-learned-agent.md](docs/results/phase3-learned-agent.md)).

| Agent | Clean | 5% misplays | 10% misplays (mean lines) |
|---|---|---|---|
| Baseline (CEM) | 100/100 reach the cap | 100/100 reach the cap | 770 |
| Learned v1 (bf16) | 100/100 reach the cap | 100/100 reach the cap | 1,980 |
| Learned v1 (fp32, as shipped) | 100/100 reach the cap | 100/100 reach the cap | 2,653 |

On the phone (Galaxy S22, Zen mode), the screenshot agent places about one piece per second. Through the
game API it places about 4.2 pieces per second; choosing a move takes about 0.13 s, and most of the rest is
the game's own spawn and line-clear delays.

## Status

Phases 0–5 of the brief are done. Phase 6 (long soak tests on the phone and measuring the sim-to-real gap)
is in progress.

## Running it

Python (simulator, training, evaluation, export):

```sh
uv sync
uv run pytest
```

Android (needs JDK 17 and the Android SDK):

```sh
cd android
./gradlew :core:test :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Then follow the on-phone steps in [android/README.md](android/README.md).

Choosing the model the phone plays (also in the app's Model menu; see ADR 0008):

```sh
python tools/phone_model.py list
python -m export.export_onnx --checkpoint runs/<run>/best.pt --out export/<name>.onnx
python tools/phone_model.py install export/<name>.onnx --use   # swaps within a few seconds, even mid-game
python tools/phone_model.py use value_v1
```

## Layout

- `docs/`: rules spec, ADRs (`docs/decisions/`), results (`docs/results/`), device notes
- `sim/reference/`: pure-Python rules (source of truth); `sim/vectorized/`: batched GPU simulator
- `train/`, `eval/`, `export/`: training, evaluation, ONNX export; `train/value_rl/checkpoints/v1.pt` is the shipped model
- `testdata/vectors/`: shared JSON test vectors (Python ↔ Kotlin); `testdata/screens/`: golden screenshots from the phone
- `tools/phone_model.py`: lists, installs and switches the models on the phone over adb
- `tools/oracle/`: builds the game's own engine on the JVM to generate ground-truth games
- `android/`: the Kotlin app
- `game-mod/`: optional patch adding the agent API to the game, with build steps
- `scripts/`: benchmarks and test-vector generators
