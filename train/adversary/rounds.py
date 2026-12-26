"""Alternating rounds (ADR 0013, Phase E): fine-tune the Player, then the Adversary, and repeat.

Runs on one Spark by itself, detached. Each half round is a normal training run with its own log and
resumable checkpoint. Opponents come from a pool of all earlier versions, the newest with more weight. The
Player always gets normal 7-bag games too. Every version is kept in <out>/<name>/pool/.

    python -m train.adversary.rounds --name rounds_a --players v1.pt p1.pt --adversaries a1.pt \
        --minutes-player 35 --minutes-adversary 25 --stop-at 05:30

Start the same command again to continue after an interruption. `touch <out>/<name>/STOP` ends it after
the current half round.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


def blocks(paths: list[Path], total: int) -> list[tuple[Path, int]]:
    """Split `total` games: half to the newest version, the rest evenly over the older ones."""
    if len(paths) == 1:
        return [(paths[0], total)]
    old = total // 2 // (len(paths) - 1)
    return [(p, old) for p in paths[:-1]] + [(paths[-1], total - old * (len(paths) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--players", nargs="+", required=True, help="oldest first")
    ap.add_argument("--adversaries", nargs="+", required=True, help="oldest first")
    ap.add_argument("--player-config", default="train/configs/player_rounds.json")
    ap.add_argument("--adversary-config", default="train/configs/adversary_rounds.json")
    ap.add_argument("--minutes-player", type=float, default=35)
    ap.add_argument("--minutes-adversary", type=float, default=25)
    ap.add_argument("--max-rounds", type=int, default=99)
    ap.add_argument("--pool-size", type=int, default=5, help="newest versions used as opponents")
    ap.add_argument("--stop-at", help="HH:MM local time: start no half round that would end after it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--avoid", action="store_true",
                    help="careful rounds: the Player also meets each Adversary with avoidable penalties forbidden, "
                         "and the Adversary mostly trains and is chosen that way")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = Path(args.out)
    pool = out / args.name / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    stop = None
    if args.stop_at:
        h, m = map(int, args.stop_at.split(":"))
        stop = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        stop += timedelta(days=stop < datetime.now())
    for kind, given in (("player", args.players), ("adversary", args.adversaries)):
        for i, p in enumerate(given):  # the starting versions: 00a, 00b, ... sort before round 01
            dst = pool / f"{kind}_00{chr(97 + i)}.pt"
            if not dst.exists():
                shutil.copyfile(p, dst)

    def half(kind: str, r: int, minutes: float, overrides: dict) -> bool:
        dst = pool / f"{kind}_{r:02d}.pt"
        if dst.exists():
            return True
        if (out / args.name / "STOP").exists() or (stop and datetime.now() + timedelta(minutes=minutes) > stop):
            print(f"{datetime.now():%H:%M} stopping before {kind} round {r}", flush=True)
            return False
        name = f"{args.name}/{kind}_{r:02d}"
        module, config = {"player": ("train_player", args.player_config),
                          "adversary": ("train_adversary", args.adversary_config)}[kind]
        overrides |= {"name": name, "max_minutes": minutes, "seed": args.seed * 1000 + r}
        cmd = [sys.executable, "-u", "-m", f"train.adversary.{module}", "--config", config, "--out", str(out), "--resume"]
        for k, v in overrides.items():
            cmd += ["--set", f"{k}={json.dumps(v)}"]
        run = out / name
        run.mkdir(parents=True, exist_ok=True)
        print(f"{datetime.now():%H:%M} {kind} round {r}: {json.dumps(overrides)}", flush=True)
        for attempt in range(3):
            with (run / "train.log").open("a") as f:
                code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
            if code == 0:
                break
            print(f"{datetime.now():%H:%M} {kind} round {r} exited with {code} (attempt {attempt + 1})", flush=True)
            time.sleep(20)
        else:
            raise SystemExit(f"{name} failed three times: see {run / 'train.log'}")
        shutil.copyfile(run / "best.pt", dst)
        return True

    base = json.loads(Path(args.player_config).read_text())
    fixed = base["groups"]
    versus = base.pop("versus_envs")
    for r in range(1, args.max_rounds + 1):
        rivals = sorted(pool.glob("adversary_*.pt"))
        rivals = [p for p in rivals if p.stem < f"adversary_{r:02d}"][-args.pool_size:]
        groups = fixed + [{"dealer": f"{p.stem}={p}", "envs": k} for p, k in blocks(rivals, versus)]
        newest = [f"{p.stem}={p}" for p in rivals[-2:]]
        if args.avoid:
            groups = fixed + [{"dealer": f"{kind}{p.stem}={p}", "envs": k // 2}
                              for p, k in blocks(rivals, versus) for kind in ("", "avoid:")]
            newest = [newest[-1], f"avoid:{newest[-1]}"]
        mine = [p for p in sorted(pool.glob("player_*.pt")) if p.stem < f"player_{r:02d}"]
        if not half("player", r, args.minutes_player,
                    {"init": str(mine[-1]), "groups": groups, "val_dealers": newest + base["val_dealers"]}):
            return
        players = [p for p in sorted(pool.glob("player_*.pt")) if p.stem <= f"player_{r:02d}"][-args.pool_size:]
        weighted = players[:-1] + [players[-1]] * max(1, len(players) - 1)
        careful = {"val_avoid": True, "avoid_games": 0.7} if args.avoid else {}
        if not half("adversary", r, args.minutes_adversary,
                    {"init": str(rivals[-1]), "players": [str(p) for p in weighted]} | careful):
            return


if __name__ == "__main__":
    main()
