"""An Adversary that sets the odds of the next shape; the piece is then drawn at random from them.

No penalties and no p-value: one dial limits how far the odds may move from 1 in 7. Two kinds of dial:

  mix   with chance d the piece is the Adversary's favourite, otherwise it is uniformly random. d = 0 is a random dealer,
        d = 1 full control.
  tilt  odds proportional to exp(q / t), where q is how much the Adversary gains from each shape. The same t holds on every
        turn, so the odds hardly move while the shapes matter equally, and move a lot when one of them hurts. For a given
        total distance from random (in bits), no other odds gain the Adversary more. t = inf is a random dealer.

The lean is reported in bits per piece: the average KL divergence of the odds from uniform. 0 is random, log2(7) = 2.81 full control.

    python -m train.adversary.dial --player CKPT --source judge --source NAME=CKPT --mix 0.3 --tilt 0.5 [--save DIR]

`judge` scores a shape by how much the (win-trained) Player's own chance of winning drops if that shape comes next.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from eval.harness import zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import SHAPES, PenaltyConfig

from . import game as G, match as M, win as W
from .model import encode, load_adversary, load_player

COUNT = PenaltyConfig(3.0, 3, 280, p_limit=1e-9, carry=True)  # counts the picks, which both networks see, but never penalizes


def odds(q: torch.Tensor, kind: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """(N, 7) chances. `kind` (N,): 0 = mix with d = x, 1 = tilt with t = x."""
    best = torch.nn.functional.one_hot(q.argmax(1), SHAPES).double()
    d = x.double().unsqueeze(1)
    mix = d * best + (1 - d) / SHAPES
    q = (q - q.amax(1, keepdim=True)).double()
    return torch.where((kind == 0).unsqueeze(1), mix, torch.softmax(q / d.clamp(min=1e-6), 1))


def bits(p: torch.Tensor) -> torch.Tensor:
    return (p * torch.log2((p * SHAPES).clamp(min=1e-12))).sum(1)


def even_at(pieces: torch.Tensor, won: torch.Tensor) -> int | None:
    """The piece limit at which the Player would win half the matches. Read off directly if half were lost, and otherwise
    estimated from the losses per piece, which settle to a constant rate after the opening."""
    if int((~won).sum()) * 2 > len(won):
        return int(pieces.float().quantile(0.5))
    lost = int((~won).sum())
    return round(math.log(2) * int(pieces.sum()) / lost) if lost >= 5 else None


def judge(net, b: V.Batch, pen, cap) -> torch.Tensor:
    return -W.penalty_values(net, b, pen, cap).clamp(-30, 30)


@torch.no_grad()
def play(net, score, dials: list[tuple[str, float]], games: int, cap: int, device="cuda", kind="val", save=None) -> list[dict]:
    """`score(b, pen, cap)` -> (N, 7), larger = better for the Adversary. All dials play in one batch."""
    n = games * len(dials)
    per = lambda v, t: torch.tensor(v, dtype=t, device=device).repeat_interleave(games)  # noqa: E731
    how, x = per([int(k == "tilt") for k, _ in dials], torch.int64), per([v for _, v in dials], torch.float64)
    arena = G.Arena(V.reset(zen_rules(M.seeds_for(kind, games) * len(dials)), device), COUNT, [(n, G.Uniform(3))], device, cap)
    gen = torch.Generator(device=device).manual_seed(2)
    row = torch.arange(n, device=device)
    pieces, won = torch.zeros(n, dtype=torch.int64, device=device), torch.zeros(n, dtype=torch.bool, device=device)
    lean = torch.zeros(n, dtype=torch.float64, device=device)
    picks = torch.full((n, cap), -1, dtype=torch.int8, device=device)
    ratio = torch.zeros(n, cap, device=device)  # log(the odds given to the shape that came / (1/7))
    now = None

    def deal(turn: G.Turn, _) -> torch.Tensor:
        nonlocal now
        p = odds(score(turn.b, turn.pen, turn.cap), how[row], x[row])
        lean[row] += bits(p) * (turn.b.pieces > 0)
        s = torch.multinomial(p, 1, generator=gen).squeeze(1)
        now = torch.log(p.gather(1, s.unsqueeze(1)).squeeze(1) * SHAPES)
        return s

    for t in range(cap):
        d = arena.deal(None, deal)
        picks[row, t] = torch.where(d.first, -1, d.shape).to(torch.int8)
        ratio[row, t] = torch.where(d.first, 0, now).float()
        s, aft, q, _, _ = W.placements(net, arena.b, arena.pen, cap)
        after = aft.after.take(G.chosen_row(q, s, aft, arena.b.n))
        lost = G.topped_out(after)
        over = lost | (after.pieces >= cap)
        pieces[row[over]], won[row[over]] = after.pieces[over], ~lost[over]
        arena.advance(after)
        keep = (~over).nonzero().flatten()
        if len(keep) == 0:
            break
        if len(keep) < len(row):
            arena.keep(keep)
            row = row[keep]
    out = []
    for i, (k, v) in enumerate(dials):
        at = slice(i * games, (i + 1) * games)
        out.append({"dial": k, "at": v, "player_won": round(float(won[at].float().mean()), 3),
                    "even_at": even_at(pieces[at], won[at]),
                    "median_pieces": statistics.median(pieces[at].tolist()), "bits": round(float(lean[at].sum() / pieces[at].sum()), 3)})
        if save:
            torch.save({"picks": picks[at].cpu(), "ratio": ratio[at].cpu(), "even_at": out[-1]["even_at"], "rank": torch.full((games, 1), -1), "capped": won[at].tolist()}, f"{save}.{k}{v}.pt")
    return out


def source(spec: str, player, device):
    if spec == "judge":
        return "judge", lambda b, pen, cap: judge(player, b, pen, cap)
    name, path = spec.split("=", 1)
    net = load_adversary(path, device)
    return name, lambda b, pen, cap: G.values(net, *encode(b, pen, net.context, cap))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--mix", type=float, action="append", default=[])
    ap.add_argument("--tilt", type=float, action="append", default=[])
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--seeds", choices=("val", "eval"), default="val")
    ap.add_argument("--nohold", action="store_true", help="the Player may not use Hold")
    ap.add_argument("--save", help="folder for the picks, for `looks report`")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    net = load_player(a.player, a.device)
    net.nohold = a.nohold or net.nohold
    dials = [("mix", v) for v in a.mix] + [("tilt", v) for v in a.tilt]
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
    for spec in a.source:
        name, score = source(spec, net, a.device)
        for r in play(net, score, dials, a.games, a.cap, a.device, a.seeds, a.save and f"{a.save}/{name}"):
            print(json.dumps({"source": name, "hold": not net.nohold} | r), flush=True)


if __name__ == "__main__":
    main()
