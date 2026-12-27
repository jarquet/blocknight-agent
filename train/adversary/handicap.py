"""How much must the Player be held back before an Adversary whose pieces look random wins half the matches?

    python -m train.adversary.handicap --player CKPT --dealer uniform --dealer NAME=CKPT --p-limit 0.005 \
        --handicap rows=10 --handicap slip=0.05 --handicap nohold [--handicap rows=20,nohold]

Handicaps: rows=K, a grey row with one random gap rises from the floor every K pieces (it ends the match if the new piece
then has no room); slip=P, a share P of the pieces lands in a random legal place; nohold, the Player may not use Hold.
All handicaps play in one batch, on the order rule (sim/vectorized/order.py) and validation seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from eval.harness import zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import PenaltyConfig

from . import game as G, match as M, win as W
from .model import load_player


def raise_row(b: V.Batch, mask: torch.Tensor, hole: torch.Tensor) -> tuple[V.Batch, torch.Tensor]:
    """The board one row up, with a grey row under it, where `mask` is set; and which games that ends."""
    up = torch.cat([torch.full_like(b.board[:, :1], 8), b.board[:, :-1]], 1)
    up[torch.arange(b.n, device=hole.device), 0, hole] = 0
    board = torch.where(mask.view(-1, 1, 1), up, b.board)
    u = lambda t: t.unsqueeze(1)  # noqa: E731
    fits = V.can_place(board, u(b.piece), u(b.rot), u(b.x), u(b.y)).squeeze(1)
    return V.replace(b, board=board), mask & ~fits


@torch.no_grad()
def play(net, dealer, handicaps: list[dict], games: int, cap: int, rule: PenaltyConfig, device="cuda", save=None) -> list[dict]:
    n = games * len(handicaps)
    per = lambda k, dtype: torch.tensor([h.get(k, 0) for h in handicaps], dtype=dtype, device=device).repeat_interleave(games)  # noqa: E731
    every, slip, nohold = per("rows", torch.int64), per("slip", torch.float32), per("nohold", torch.bool)
    arena = G.Arena(V.reset(zen_rules(M.seeds_for("val", games) * len(handicaps)), device), rule, [(n, dealer)], device, cap)
    gen = torch.Generator(device=device).manual_seed(1)
    row, pieces, won = torch.arange(n, device=device), torch.zeros(n, dtype=torch.int64, device=device), torch.zeros(n, dtype=torch.bool, device=device)
    picks = torch.full((n, cap), -1, dtype=torch.int8, device=device)
    for p in range(cap):
        d = arena.deal(lambda b, rows: W.penalty_values(net, b, arena.pen.take(rows), cap).argmax(1))
        picks[row, p] = torch.where(d.first, -1, d.shape).to(torch.int8)
        b = arena.b
        s, aft, q, _, _ = W.placements(net, b, arena.pen, cap)
        held = s.hold[aft.game, aft.slot].bool()
        q = torch.where(nohold[row][aft.game] & held, -3 * W.SURE, q)
        slips = torch.rand(b.n, generator=gen, device=device) < slip[row]
        q = torch.where(slips[aft.game], torch.rand(len(q), generator=gen, device=device) - 9.0 * (nohold[row][aft.game] & held), q)
        after = aft.after.take(G.chosen_row(q, s, aft, b.n))
        lost = G.topped_out(after)
        k = every[row]
        due = ~lost & (k > 0) & ((p + 1) % k.clamp(min=1) == 0)
        after, crushed = raise_row(after, due, torch.randint(0, V.W, (b.n,), generator=gen, device=device))
        lost = lost | crushed
        over = lost | (after.pieces >= cap)
        pieces[row[over]] = after.pieces[over]
        won[row[over]] = ~lost[over]
        arena.advance(after)
        keep = (~over).nonzero().flatten()
        if len(keep) == 0:
            break
        if len(keep) < len(row):
            arena.keep(keep)
            row = row[keep]
    if save:  # for train.adversary.looks report
        torch.save({"picks": picks.cpu(), "rank": torch.full((n, 1), -1), "capped": won.tolist()}, save)
    out = []
    for i, h in enumerate(handicaps):
        at = slice(i * games, (i + 1) * games)
        out.append({"handicap": h, "player_won": round(float(won[at].float().mean()), 3), "median_pieces": statistics.median(pieces[at].tolist())})
    return out


def parse(text: str) -> dict:
    out = {}
    for part in filter(None, text.split(",")):
        k, _, v = part.partition("=")
        out[k] = True if k == "nohold" else int(v) if k == "rows" else float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--dealer", action="append", required=True)
    ap.add_argument("--handicap", action="append", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--p-limit", type=float, default=0.005)
    ap.add_argument("--save", help="write the picks (one dealer), for `looks report`")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    net = load_player(a.player, a.device)
    rule = PenaltyConfig(3.0, 3, 280, "worsening", p_limit=a.p_limit, carry=True, order=True)
    for spec in a.dealer:
        name, dealer = M.make_dealer(spec if spec == "uniform" else f"avoid:{spec}", net, a.device)
        for r in play(net, dealer, [parse(h) for h in a.handicap], a.games, a.cap, rule, a.device, a.save):
            print(json.dumps({"dealer": name, "p_limit": a.p_limit} | r), flush=True)


if __name__ == "__main__":
    main()
