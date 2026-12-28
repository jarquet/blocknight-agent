# blocknight-agent

An agent that plays falling-block games entirely on an Android phone. Its neural networks were trained on
two NVIDIA DGX Sparks and run offline on a Samsung Galaxy S22, playing
[Block Night](docs/decisions/0001-game-choice.md), an open-source (MIT) game. The app has no INTERNET
permission.

It plays in two ways:

- **Through the screen.** It reads the unmodified F-Droid game from screenshots and taps the on-screen
  buttons through an Android AccessibilityService.
- **Through a game API.** Our [public fork of Block Night](https://github.com/jarquet/block-night) installs
  beside the original. It tells the agent the board as each piece appears and takes its moves through the
  game's own input path. This is much faster, and it is how the long Marathon games below were played.

<p align="center"><img src="docs/results/marquee-board-blocknight-agent.gif" alt="The agent spelling BLOCKNIGHT-AGENT in the gaps of its stack on Marquee Board, shown sideways" width="640"></p>

*The agent playing Marquee Board, a game mode in [our fork of Block Night](https://github.com/jarquet/block-night)
([ADR 0011](docs/decisions/0011-marquee-board.md)). It leaves gaps in its stack that spell "BLOCKNIGHT-AGENT."
Turn the phone on its side to read it, and the message scrolls by as the game removes the bottom rows. This is
7 minutes on the Galaxy S22, sped up to 20 seconds.*

> **This is the `adversary-training` branch.** It adds a second network, the Adversary, that sets the odds of the
> pieces and tries to make the Player top out. The two play match after match on the phone, in a new mode of our
> Block Night fork. See [Player vs Adversary](#player-vs-adversary). Everything else here is the same as on `main`.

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
   screenshots. With the game API, it reads no pixels at all. The fork is the submodule
   `game-mod/block-night` (ADR 0012, [game-mod/README.md](game-mod/README.md)).
7. **Playing fast on a hot phone.** The agent plans the next move while the current piece falls, and uses a
   quicker search when it is short of time ([ADR 0009](docs/decisions/0009-quick-search.md)). The game also
   links to the agent so that Android gives both the phone's fast cores
   ([ADR 0012](docs/decisions/0012-game-binds-agent.md)).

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

### On the phone

- **Speed.** In Zen, the agent places about one piece per second from screenshots, and about 4.2 per second
  through the game API, where most of the time is the game's own spawn and line-clear delays.
- **Longest finished Marathon:** 3,536,087,602 points, 774,845 lines and 1,937,142 pieces, from December 21 to
  25, 2026, through the game API with the points model. It ended when the phone overheated in direct sun and
  its moves arrived too late.
- **Sun test after the fix:** on December 26, 2026, the next Marathon kept playing in direct sun for 2 hours
  13 minutes while the phone throttled, with no mistakes or late moves. It was at 852 million points and still
  running at the last check.

## Models

All of these are in `export/` and are bundled into the app, which can switch between them mid-game
([ADR 0008](docs/decisions/0008-model-selection.md)).

| Model | Mode | What it was trained for |
|---|---|---|
| `value_v1` (default) | Zen | Clearing lines and surviving |
| `value_marathon_points` | Marathon | Points, with bonuses for four-line clears, back-to-backs and combos |
| `value_marquee` | Zen | Spelling a message in the gaps of its stack ([ADR 0010](docs/decisions/0010-zen-marquee.md)) |
| `value_marquee_board` and its `_frame`, `_night` and `_agent` versions | Marquee Board | Spelling larger, readable letters on a 20-column board. This mode exists only in our fork ([ADR 0011](docs/decisions/0011-marquee-board.md)) |

## Player vs Adversary

The Player places the pieces, without Hold, and the Adversary influences which piece comes next. The Player wins a
match by placing 4,800 pieces without topping out; the Adversary wins if the Player tops out first. The goal is a match-up
that each side wins about half the time over days of play on the phone.

**The Adversary sets odds, not pieces.** After every piece it looks at the board and gives each of the seven shapes a
chance of coming next. The game then draws the piece at random from those odds and shows it as Next.

**One dial sets the balance.** It limits how far the odds may move from 1 in 7; there are no other rules. Near-random
odds let the Player win nearly every match, and strong ones let the Adversary win. In simulated matches of 4,800 pieces
(validation games):

| Dial (larger is closer to random) | 0.025 | 0.03 | 0.0325 | **0.0335** | 0.0345 | 0.035 |
|---|---|---|---|---|---|---|
| Player wins | 22% | 38% | 48% | **52%** | 55% | 56% |
| Matches | 300 | 300 | 400 | 800 | 400 | 300 |

**How random are the pieces?** Close, but not perfectly random. In simulated matches at 0.03, each shape is between 13.8% and
14.9% of the pieces (random: 14.3%), and a chi-square test that sees only the pieces flags 13% of matches at the 1% level.
A likelihood ratio, which knows the odds the Adversary gave, exposes nearly every match. With Hold the Player is so strong that the
Adversary has to lean visibly to win, which is why matches are played without it.

**On the phone.** Free play has a "Player vs Adversary" card in the fork's `adversary-mode` branch. The game draws the
pieces and keeps the queue and the tally of wins; the agent app runs both networks. The Galaxy S22 plays about 14 pieces
a second, so a full match takes about 5.4 minutes, and the next one starts by itself. `python -m export.export_match` writes
the networks and the test vectors that the agent app is checked against, and `python -m scripts.phone_pieces` records the
pieces dealt on the phone.

An earlier version let the Adversary pick every piece and penalized picks that strayed too far from random. It balanced
the wins, but the pieces were visibly not random; the decision record has the details.

- [Decision record](docs/decisions/0013-adversary.md): rules, networks and training
- [Results and working log](docs/results/adversary-overnight.md), with the commands to reproduce them; the
  match data is in [docs/results/adversary/](docs/results/adversary/)

## Status

On this branch, Player vs Adversary runs on the phone with the odds dial since December 28. Next: measuring the split
and the dealt pieces there over many matches.

Phases 0 to 5 of the brief are done. Phase 6, long unattended runs on the phone and measuring how play there
differs from the simulator, is in progress. The project has also grown past the brief, which planned only for
the unmodified game: the game API, the Marathon points model and the marquee modes came later.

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
- `train/`: training: the baseline (`baseline_cem/`), the Zen and Marathon networks (`value_rl/`) and the marquee
  modes (`marquee/`, `marquee_board/`), and the Adversary with the Players that face it (`adversary/`);
  `train/value_rl/checkpoints/v1.pt` is the checkpoint of `value_v1`
- `eval/`: evaluation; `export/`: ONNX export and the exported models
- `sim/reference/penalty.py`, `sim/vectorized/penalty.py`, `sim/vectorized/chance.py`: the rules that limit the
  Adversary
- `testdata/vectors/`: shared JSON test vectors (Python ↔ Kotlin); `testdata/screens/`: golden screenshots from the phone
- `tools/marquee_board_render.py`: draws the Marquee Board message from the phone's log
- `tools/phone_model.py`: lists, installs and switches the models on the phone over adb
- `tools/oracle/`: builds the game's own engine on the JVM to generate ground-truth games
- `android/`: the Kotlin app
- `game-mod/`: the optional game build with the agent API and Marquee Board, as a submodule, with build steps
- `scripts/`: benchmarks and test-vector generators
