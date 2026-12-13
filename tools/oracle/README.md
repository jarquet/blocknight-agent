# Block Night oracle

Compiles Block Night's own rules engine (`core/model`, `core/random`, `core/rules`, `core/search`)
from a checkout pinned at commit `46fc444392bbea4351d9595c4f31be16d879139e` (see ADR 0001) and
writes the replay logs in `testdata/oracle/`. `tests/test_oracle_parity.py` replays them through
`sim/reference` and must match bit for bit.

```sh
git clone https://github.com/SyscallBrain/block-night <dir> && git -C <dir> checkout 46fc444
<dir>/gradlew -p tools/oracle run -PblocknightDir=<dir> --args="--out ../../testdata/oracle --piece-limit 300"
```

Options: `--seed` (default 20261212), `--tick-games` (200), `--tick-limit` (2000 ticks),
`--placement-games` (200), `--piece-limit` (150).

Outputs (gzipped JSON lines):

- `bags.jsonl.gz`: the first 20 bags for 50 seeds, including edge seeds 0, 1, -1, Long.MAX/MIN.
- `tick_games.jsonl.gz`: random rules (Zen, Marathon, Sprint, Ultra; speeds 1–15; hold on/off;
  random openings and starting boards) with random per-tick commands, and the full-state hash
  after every tick.
- `placement_games.jsonl.gz`: step-mode games. For every piece: the PlacementFinder count and an
  FNV digest of the whole list, the chosen index (uniform, greedy, or greedy with 10% random), and
  the full-state hash after `lockAndSpawn`.

The full-state hash field order lives in `Main.kt:fullHash` and must match
`sim/reference/engine.full_state_values`.
