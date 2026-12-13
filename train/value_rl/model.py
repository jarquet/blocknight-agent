"""Afterstate value network: a small CNN over the board plus piece context.

Input (see `encode`):
  board   (N, 1, 24, 10)  occupancy of rows 0..23 (the visible 20 plus spawn headroom), row 0 at the bottom
  context (N, 16)         one-hot next piece (7), one-hot hold (8, index 0 = empty), hold_used (1)

The next piece is the first preview slot, which is visible on the phone. Output: a scalar estimate of
the discounted future lines from this afterstate. Kept under ~2 MB once exported (ADR 0004).
"""

from __future__ import annotations

import torch
from torch import nn

from sim.vectorized import env as V

ROWS = 24
CONTEXT = 16


def encode(after: V.Batch) -> tuple[torch.Tensor, torch.Tensor]:
    board = (after.board[:, :ROWS] != 0).unsqueeze(1).float()
    ctx = torch.zeros(after.n, CONTEXT, device=after.device)
    has_next = after.piece > 0
    ctx[has_next, (after.piece[has_next] - 1)] = 1.0
    ctx[torch.arange(after.n, device=after.device), 7 + after.hold] = 1.0
    ctx[:, 15] = after.hold_used.float()
    return board, ctx


class ValueNet(nn.Module):
    def __init__(self, channels: int = 32, hidden: int = 128):
        super().__init__()
        c = channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),       # 12 x 5
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),   # 6 x 3
        )
        self.head = nn.Sequential(
            nn.Linear(2 * c * 6 * 3 + CONTEXT, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.conv(board).flatten(1)
        return self.head(torch.cat([h, ctx], 1)).squeeze(1)


def param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * 4 for p in model.parameters())
