"""Batched PenaltyRule: the same rule as sim/reference/penalty.py for N games at once.

Kept apart from env.Batch on purpose: a pick is made once per turn, so the history has no reason to
travel through the afterstate expansion. All comparisons use float64 with the reference's order of
operations, so both give bit-identical skews.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

SHAPES = 7
_P = 1 / SHAPES


@dataclass(frozen=True)
class PenaltyConfig:
    threshold_sd: float = 3.0
    penalty_picks: int = 3
    window: int | None = 70
    trigger: str = "worsening"
    min_picks: int = 14
    p_limit: float | None = None  # if set, the rule of chance.py replaces the count rule: only window and picks still apply
    carry: bool = False           # chance rule only: the history, and a running penalty, go on into the next match

    order: bool = False           # with p_limit: the stricter rule of order.py, which also tests the order of the picks

    def __post_init__(self) -> None:
        assert self.trigger in ("worsening", "any")
        assert self.min_picks >= 1 and (self.window is None or self.window >= self.min_picks)


OFF = PenaltyConfig(threshold_sd=float("inf"))  # counts, but never starts a penalty


def z_of(counts: torch.Tensor) -> torch.Tensor:
    """(..., 7) counts -> signed z per shape (float64); 0 where nothing is counted."""
    n = counts.sum(-1, keepdim=True).double()
    sd = torch.sqrt(n * _P * (1 - _P))
    return torch.where(n > 0, (counts.double() - n * _P) / torch.where(n > 0, sd, torch.ones_like(sd)), 0.0)


def skew_of(counts: torch.Tensor) -> torch.Tensor:
    return z_of(counts).abs().amax(-1)


class PenaltyRules:
    """Mutable state for N games. Shapes are 0..6 (piece code - 1)."""

    def __init__(self, n: int, cfg: PenaltyConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.size = 70  # scale of `n` as a network input
        w = cfg.window or 1
        self.hist = torch.zeros(n, w, dtype=torch.int64, device=device)
        self.total = torch.zeros(n, dtype=torch.int64, device=device)   # picks ever counted
        self.counts = torch.zeros(n, SHAPES, dtype=torch.int64, device=device)
        self.left = torch.zeros(n, dtype=torch.int64, device=device)    # penalty pieces left

    @property
    def n(self) -> torch.Tensor:
        return self.counts.sum(1)

    def z(self) -> torch.Tensor:
        return z_of(self.counts)

    def skew(self) -> torch.Tensor:
        return skew_of(self.counts)

    def _without_oldest(self) -> torch.Tensor:
        """Counts once the pick that is about to leave the window has left it."""
        if self.cfg.window is None:
            return self.counts
        full = self.total >= self.cfg.window
        oldest = self.hist.gather(1, (self.total % self.cfg.window).unsqueeze(1))
        return self.counts.scatter_add(1, oldest, -full.to(torch.int64).unsqueeze(1))

    def _breaks(self, before: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        after = skew_of(counts)
        broke = (counts.sum(-1) >= self.cfg.min_picks) & (after > self.cfg.threshold_sd)
        return broke if self.cfg.trigger == "any" else broke & (after > before)

    def would_trigger(self) -> torch.Tensor:
        """(N, 7): would picking each shape now start a penalty? (False during a penalty.)"""
        each = self._without_oldest().unsqueeze(1) + torch.eye(SHAPES, dtype=torch.int64, device=self.left.device)
        return self._breaks(self.skew().unsqueeze(1), each) & (self.left == 0).unsqueeze(1)

    def record(self, shape: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Record the chosen shapes where mask is set. Returns where this starts a penalty."""
        mask = torch.ones_like(self.left, dtype=torch.bool) if mask is None else mask
        penalty = mask & (self.left > 0)
        counted = mask & (self.left == 0)
        after = self._without_oldest().scatter_add(1, shape.unsqueeze(1), torch.ones_like(shape).unsqueeze(1))
        started = counted & self._breaks(self.skew(), after)
        if self.cfg.window is not None:
            slot = (self.total % self.cfg.window).unsqueeze(1)
            old = self.hist.gather(1, slot)
            self.hist = self.hist.scatter(1, slot, torch.where(counted.unsqueeze(1), shape.unsqueeze(1), old))
        self.counts = torch.where(counted.unsqueeze(1), after, self.counts)
        self.total = self.total + counted.to(torch.int64)
        self.left = torch.where(started, self.cfg.penalty_picks, self.left - penalty.to(torch.int64))
        return started

    def reset(self, mask: torch.Tensor) -> None:
        """Empty history and no penalty where mask is set (a new game)."""
        self.counts = torch.where(mask.unsqueeze(1), 0, self.counts)
        self.total = torch.where(mask, 0, self.total)
        self.left = torch.where(mask, 0, self.left)

    def take(self, index: torch.Tensor) -> "PenaltyRules":
        out = object.__new__(PenaltyRules)
        out.cfg, out.size = self.cfg, self.size
        out.hist, out.total, out.counts, out.left = (t[index] for t in (self.hist, self.total, self.counts, self.left))
        return out
