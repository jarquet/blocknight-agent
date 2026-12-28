"""The Adversary's network: Q-values of the 7 shapes it can deal next.

Input (see `encode`), the state right after the Player's move and before Next is filled:
  board   (N, 1, 24, 10)  occupancy of rows 0..23, without the active piece
  context (N, 25)         one-hot active piece (7), one-hot hold (8, index 0 = empty), hold_used (1),
                          signed z of each shape / 3 (7), counted picks / 70 (1), penalty pieces left / 5 (1)

Under the chance rule (sim/vectorized/chance.py) 28 more context values follow, see `ChanceRules.extra`. A
network without them can still play under that rule: it does not see them.

The convolutions have the same layout as the Player's ValueNet, so they can start from its weights.
"""

from __future__ import annotations

import torch
from torch import nn

from sim.vectorized import env as V
from sim.vectorized.order import OrderRules
from sim.vectorized.penalty import SHAPES, PenaltyRules
from train.value_rl.model import ROWS, ValueNet, load_widened

CONTEXT = 25
CHANCE_CONTEXT = CONTEXT + 28
MATCH_CONTEXT = CHANCE_CONTEXT + 1  # and the pieces left to the cap / 300, which the winning Player sees too
ORDER_CONTEXT = MATCH_CONTEXT + OrderRules.MORE  # and the other tests of the order rule (sim/vectorized/order.py)


def encode(b: V.Batch, pen: PenaltyRules, context: int = CONTEXT, cap=None) -> tuple[torch.Tensor, torch.Tensor]:
    board = (b.board[:, :ROWS] != 0).unsqueeze(1).float()
    ctx = torch.zeros(b.n, CONTEXT, device=b.device)
    ctx.scatter_(1, (b.piece - 1).clamp(min=0).unsqueeze(1), (b.piece > 0).float().unsqueeze(1))
    ctx.scatter_(1, 7 + b.hold.unsqueeze(1), 1.0)
    ctx[:, 15] = b.hold_used.float()
    ctx[:, 16:23] = (pen.z() / 3).float()
    ctx[:, 23] = pen.n.float() / pen.size
    ctx[:, 24] = pen.left.float() / 5
    if context > CONTEXT:
        ctx = torch.cat([ctx, pen.extra()], 1)
    if context >= MATCH_CONTEXT:
        ctx = torch.cat([ctx, ((cap - b.pieces).clamp(0, 400).float() / 300).unsqueeze(1)], 1)
    if context == ORDER_CONTEXT:
        ctx = torch.cat([ctx, pen.more()], 1)
    return board, ctx


class AdversaryNet(nn.Module):
    def __init__(self, channels: int = 32, hidden: int = 256, context: int = CONTEXT):
        super().__init__()
        self.context = context
        self.channels, self.hidden = channels, hidden
        self.conv = ValueNet(channels, 8).conv
        self.head = nn.Sequential(nn.Linear(2 * channels * 6 * 3 + context, hidden), nn.ReLU(),
                                  nn.Linear(hidden, SHAPES))

    def forward(self, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(board).flatten(1), ctx], 1))


def load_adversary(path, device="cpu", context: int | None = None) -> AdversaryNet:
    """`context` widens an older network: its new inputs start with weight zero."""
    ck = torch.load(path, map_location=device, weights_only=False)
    channels, hidden = ck["config"].get("channels", 32), ck["config"].get("hidden", 256)
    own = ck["model"]["head.0.weight"].shape[1] - 2 * channels * 6 * 3
    net = AdversaryNet(channels, hidden, context or own).to(device).eval()
    load_widened(net, ck["model"])
    return net


def load_player(path, device="cpu") -> ValueNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    net = ValueNet(cfg["channels"], cfg["hidden"], cfg.get("context", 16)).to(device).eval()
    net.wins = cfg.get("objective") == "win"  # plays for the cap instead of lines, see win.py
    net.blind = cfg.get("blind", False)
    net.nohold = cfg.get("nohold", False)
    net.load_state_dict(ck["model"])
    return net
