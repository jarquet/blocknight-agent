"""A Player that plays to win the match: reach the piece cap without topping out.

Its network is the Player's ValueNet with ten more context inputs, so it costs the phone almost nothing extra:
  16..22  signed z of each shape / 3, as the penalty rule counts them, including the piece now in Next
  23      counted picks / 70
  24      penalty pieces left / 5
  25      pieces left to the cap (at most FAR) / 300
Its output is a logit: the chance of winning from this afterstate. A top-out counts as 0, reaching the cap as 1.
The checkpoint config has "objective": "win", which `load_player` turns into `net.wins`.
"""

from __future__ import annotations

import torch

from sim.vectorized import env as V
from sim.vectorized.penalty import SHAPES, PenaltyRules
from train.value_rl.model import encode

from . import game as G

CONTEXT = 26
FAR = 400  # pieces left are cut off here, so a long match looks like one with 400 left until its end comes near
SURE = 1e6  # logit of a decided game


def wins(net) -> bool:
    return getattr(net, "wins", False)


def context(ctx16: torch.Tensor, pen: PenaltyRules, game: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
    match = torch.cat([pen.z() / 3, pen.n.unsqueeze(1) / pen.size, pen.left.unsqueeze(1) / 5], 1).float()
    return torch.cat([ctx16, match[game], (left.clamp(0, FAR) / 300).float().unsqueeze(1)], 1)


@torch.no_grad()
def placements(net, b: V.Batch, pen: PenaltyRules, cap):
    """(slots, afterstates, logits, board, ctx) of every placement. `cap` is a number or one per game."""
    s, aft = V.valid_afterstates(b)
    cap = torch.as_tensor(cap, device=b.pieces.device).expand(b.n)
    left = cap[aft.game] - aft.after.pieces
    board, ctx = encode(aft.after, 16)
    ctx = context(ctx, pen, aft.game, left)
    if getattr(net, "blind", False):  # trained without the match state, to tell its effect from the goal's
        ctx[:, 16:] = 0
    logit = G.values(net, board, ctx)
    logit = torch.where(G.topped_out(aft.after), -SURE, torch.where(left <= 0, SURE, logit))
    if getattr(net, "nohold", False):  # this Player may not use Hold
        logit = torch.where(s.hold[aft.game, aft.slot].bool(), -1.5 * SURE, logit)
    return s, aft, logit, board, ctx


@torch.no_grad()
def penalty_values(net, b: V.Batch, pen: PenaltyRules, cap) -> torch.Tensor:
    """(N, 7): the best placement logit if each shape were Next. `pen` is the state before this pick."""
    idx = torch.arange(b.n, device=b.pieces.device).repeat_interleave(SHAPES)
    shapes = torch.arange(SHAPES, device=idx.device).repeat(b.n)
    c = V.deal(b.take(idx), shapes + 1, torch.ones_like(idx, dtype=torch.bool))
    p = pen.take(idx)
    p.left = (p.left - 1).clamp(min=0)
    cap = torch.as_tensor(cap, device=idx.device).expand(b.n)[idx]
    _, aft, logit, _, _ = placements(net, c, p, cap)
    return torch.full((c.n,), -2 * SURE, device=idx.device).scatter_reduce(0, aft.game, logit, "amax").view(-1, SHAPES)
