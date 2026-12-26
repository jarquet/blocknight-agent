"""Generate testdata/vectors/penalty.json: the penalty rule, pick by pick, from the reference.

The batched simulator is tested against this file, and the Kotlin port will be too. Each case has the
settings and one string per field, with one character or number per pick:
  picks    shape 0..6 (the piece code - 1, so I O T S Z J L)
  player   1 where the Player made the pick (a penalty piece, not counted)
  started  1 where the pick started a penalty
  left     penalty pieces left after the pick
  skew     the skew after the pick, rounded to 9 places

    python -m scripts.make_penalty_vectors
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from sim.reference.penalty import PenaltyRule

OUT = Path(__file__).resolve().parent.parent / "testdata" / "vectors" / "penalty.json"


def pick_sequence(r: random.Random, length: int) -> list[int]:
    """Random picks with changing lopsidedness, so that penalties start, repeat and are repaired."""
    out: list[int] = []
    while len(out) < length:
        weights = [r.random() ** r.choice((0, 1, 4)) + 1e-3 for _ in range(7)]
        out += r.choices(range(7), weights, k=r.randint(5, 60))
    return out[:length]


def settings(r: random.Random, window: int | None, trigger: str) -> dict:
    return dict(threshold_sd=r.choice((2.0, 2.5, 3.0, 3.5)), penalty_picks=r.choice((1, 2, 3, 5, 7)),
                window=window, trigger=trigger, min_picks=14)


def replay(cfg: dict, picks: list[int]) -> dict:
    rule = PenaltyRule(**cfg)
    player, started, left, skew = [], [], [], []
    for s in picks:
        player.append(int(rule.chooser() == "player"))
        started.append(int(rule.record(s)))
        left.append(rule.penalty_left)
        skew.append(round(rule.skew(), 9))
    return {"settings": cfg, "picks": picks, "player": player, "started": started, "left": left, "skew": skew}


def main() -> None:
    r = random.Random(2026)
    cases = [replay(settings(r, w, t), pick_sequence(r, 200))
             for w in (70, 20, None) for t in ("worsening", "any") for _ in range(6)]
    base = dict(threshold_sd=3.0, penalty_picks=3, window=70, trigger="worsening", min_picks=14)
    even = [i % 7 for i in range(70)]
    cases += [
        replay(base, even + [3] * 25),                        # one shape past the limit
        replay(base, [i % 6 for i in range(100)]),            # starving one shape
        replay(base, [3, 4] * 40),                            # alternating S and Z
        replay(base | {"window": 14}, [0] * 30),              # the smallest window
    ]
    text = ",\n".join(json.dumps(c, separators=(",", ":")) for c in cases)
    OUT.write_text("[\n" + text + "\n]\n", encoding="utf-8", newline="\n")
    print(f"{len(cases)} cases, {sum(sum(c['started']) for c in cases)} penalties -> {OUT}")


if __name__ == "__main__":
    main()
