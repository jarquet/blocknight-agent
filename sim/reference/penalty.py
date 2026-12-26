"""The Adversary's penalty rule (docs/decisions/0013-adversary.md). This is the source of truth.

If the Adversary's own picks stray too far from uniform, the Player chooses the next few pieces.
Pure Python, no game state: the batched port (sim/vectorized/penalty.py) and later the Kotlin port are
checked against this class through testdata/vectors/penalty.json.
"""

from __future__ import annotations

from collections import deque
from math import sqrt

SHAPES = 7


class PenaltyRule:
    def __init__(self, threshold_sd=3.0, penalty_picks=3, window=70, trigger="worsening", min_picks=14):
        assert trigger in ("worsening", "any")
        assert min_picks >= 1 and (window is None or window >= min_picks)
        self.threshold_sd, self.penalty_picks = threshold_sd, penalty_picks
        self.trigger, self.min_picks = trigger, min_picks
        self.picks = deque(maxlen=window)  # the Adversary's own picks, shapes 0..6
        self.penalty_left = 0

    def skew(self) -> float:
        n = len(self.picks)
        if n == 0:
            return 0.0
        p = 1 / SHAPES
        sd = sqrt(n * p * (1 - p))
        return max(abs(self.picks.count(s) - n * p) / sd for s in range(SHAPES))

    def chooser(self) -> str:
        return "player" if self.penalty_left > 0 else "adversary"

    def record(self, shape: int) -> bool:
        """Record the piece just chosen by chooser(). Returns True if it starts a penalty."""
        if self.penalty_left > 0:  # a penalty piece: never counted
            self.penalty_left -= 1
            return False
        before = self.skew()
        self.picks.append(shape)
        after = self.skew()
        broke = len(self.picks) >= self.min_picks and after > self.threshold_sd
        if broke and (self.trigger == "any" or after > before):
            self.penalty_left = self.penalty_picks
            return True
        return False
