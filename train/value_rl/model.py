"""Afterstate value network: a small CNN over the board plus piece context.

Input (see `encode`):
  board   (N, 1, 24, 10)  occupancy of rows 0..23 (the visible 20 plus spawn headroom), row 0 at the bottom
  context (N, 16)         one-hot next piece (7), one-hot hold (8, index 0 = empty), hold_used (1)
          (N, 18)         the same, plus back-to-back (1) and the combo count (min(combo + 1, 10) / 10),
                          for the Marathon points objective, where both change what a clear is worth

The next piece is the first preview slot, which is visible on the phone. Output: a scalar estimate of
the discounted future reward from this afterstate (lines, or points / (100 x level) for Marathon). Kept under ~2 MB once exported (ADR 0004).
"""

from __future__ import annotations

import torch
from torch import nn

from sim.vectorized import env as V

ROWS = 24
CONTEXT = 16


def encode(after: V.Batch, context: int = CONTEXT) -> tuple[torch.Tensor, torch.Tensor]:
    board = (after.board[:, :ROWS] != 0).unsqueeze(1).float()
    ctx = torch.zeros(after.n, context, device=after.device)
    has_next = after.piece > 0
    ctx[has_next, (after.piece[has_next] - 1)] = 1.0
    ctx[torch.arange(after.n, device=after.device), 7 + after.hold] = 1.0
    ctx[:, 15] = after.hold_used.float()
    if context >= 18:
        ctx[:, 16] = after.b2b.float()
        ctx[:, 17] = (after.combo + 1).clamp(0, 10).float() / 10
    return board, ctx


class ValueNet(nn.Module):
    def __init__(self, channels: int = 32, hidden: int = 128, context: int = CONTEXT, planes: int = 1):
        super().__init__()
        c = channels
        self.context = context
        self.planes = planes  # input planes: occupancy, plus the marquee's target (train/marquee)
        self.conv = nn.Sequential(
            nn.Conv2d(planes, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),       # 12 x 5
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),   # 6 x 3
        )
        self.head = nn.Sequential(
            nn.Linear(2 * c * 6 * 3 + context, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.conv(board).flatten(1)
        return self.head(torch.cat([h, ctx], 1)).squeeze(1)


def load_widened(net: ValueNet, state: dict) -> None:
    """Load a checkpoint trained with a smaller context: the extra context inputs start with zero weight,
    so the widened net computes exactly what the old one did until training moves them."""
    key = "head.0.weight"
    old = state[key]
    new = net.state_dict()[key]
    if old.shape != new.shape:
        w = torch.zeros_like(new)
        w[:, : old.shape[1]] = old
        state = {**state, key: w}
    net.load_state_dict(state)


def param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * 4 for p in model.parameters())
