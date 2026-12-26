"""Lockstep agreement check: the batched sim against sim/reference, game by game.

Each game gets random rules (Zen, Marathon, Sprint; speeds 1-15; hold on or off; sometimes a random
opening or a garbage-filled starting board). Every piece, both sims enumerate hard-drop placements;
the valid slots must line up one to one with the reference's placements, one is played (uniformly
at random, or greedily on the batched afterstates so that quads, T-spins, combos, B2B and perfect
clears happen), and every step-mode field of the resulting states must match.

    python -m sim.vectorized.agreement --games 10000 --pieces 60 --device cuda

With --dealt, both sims use the writable queue instead of the seeded bag: every turn a lopsided random
dealer picks the next piece, and the penalty rule runs on both sides and must agree as well.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import replace

import torch

from sim.reference import engine as E
from sim.reference import placements as PL
from sim.reference.penalty import PenaltyRule
from sim.reference.pieces import PieceType

from . import env as V
from .penalty import PenaltyConfig, PenaltyRules

MODES = (E.Mode.ZEN, E.Mode.ZEN, E.Mode.MARATHON, E.Mode.SPRINT)


def random_rules(r: random.Random) -> E.Rules:
    mode = r.choice(MODES)
    board = [0] * (E.WIDTH * E.HEIGHT)
    roll = r.random()
    if roll < 0.3:
        for y in range(r.randint(1, 16 if roll < 0.1 else 8)):
            for x in range(E.WIDTH):
                board[y * E.WIDTH + x] = r.randint(1, 7)
            for _ in range(r.randint(1, 2)):
                board[y * E.WIDTH + r.randrange(E.WIDTH)] = 0
    elif roll < 0.4:
        for _ in range(r.randrange(60)):
            board[r.randrange(E.WIDTH * 14)] = r.randint(1, 7)
    opening = tuple(r.choice(list(PieceType)) for _ in range(r.randint(1, 14))) if r.random() < 0.2 else ()
    return E.Rules(
        mode=mode, speed_level=r.randint(1, 15), allow_hold=r.random() < 0.75,
        seed=r.randrange(-(1 << 63), 1 << 63), opening=opening, initial_board=tuple(board),
        objective_lines=40 if mode is E.Mode.SPRINT else None,
    )


def heuristic(after: V.Batch, before: V.Batch, valid: torch.Tensor) -> torch.Tensor:
    """(N, A) values of each afterstate: score gained minus height, holes and bumpiness."""
    n = before.n
    occ = after.board != 0  # (N*A, H, W)
    rows = torch.arange(1, E.HEIGHT + 1, device=occ.device).view(1, -1, 1)
    heights = (occ * rows).amax(1)  # (N*A, W)
    filled_below = occ.flip(1).cummax(1).values.flip(1)
    holes = (filled_below & ~occ).sum((1, 2))
    bump = (heights[:, 1:] - heights[:, :-1]).abs().sum(1)
    gained = after.score - before.score.repeat_interleave(V.A)
    bad = (after.outcome >= 10) | (after.zen_clears > before.zen_clears.repeat_interleave(V.A))
    v = gained * 0.05 - heights.sum(1) * 0.5 - holes * 3.0 - bump * 0.3 - bad * 1000.0
    v = v.view(n, V.A).float()
    return torch.where(valid, v, float("-inf"))


def _ref_fields(s: E.GameState) -> list[int]:
    a = s.active
    return ([int(a.type), a.rot, a.x, a.y] if a else [0, 0, 0, 0]) + [
        int(s.last_was_rotation) if a else 0, s.last_kick if a else -1,
        int(s.hold) if s.hold is not None else 0, int(s.hold_used), s.next_index, s.combo, s.streak,
        s.max_streak, int(s.back_to_back), s.score, s.lines, s.pieces, s.quads, s.tspins,
        s.perfect_clears, s.zen_clears, E.outcome_code(s.outcome)]


def _vec_fields(b: V.Batch) -> torch.Tensor:
    active = b.piece != 0
    cols = [b.piece, b.rot * active, b.x * active, b.y * active,
            (b.last_rot & active).long(), torch.where(active, b.last_kick, -1),
            b.hold, b.hold_used.long(), b.next_index, b.combo, b.streak, b.max_streak, b.b2b.long(),
            b.score, b.lines, b.pieces, b.quads, b.tspins, b.perfect_clears, b.zen_clears, b.outcome]
    return torch.stack(cols, 1)


def _deal(r: random.Random, refs, rules, b: V.Batch, pen: PenaltyRules, stats: dict, where: str):
    """One lopsided random pick per live game, through both queues and both penalty rules."""
    alive = [ref.outcome is None for ref in refs]
    picks = [r.choice((3, 4)) if r.random() < 0.4 else r.randrange(7) for _ in refs]
    first_hold = [ref.hold is None for ref in refs]
    left = pen.left.cpu().tolist()
    for i, ref in enumerate(refs):
        if alive[i]:
            if left[i] != rules[i].penalty_left:
                raise AssertionError(f"{where} game {i}: {left[i]} penalty pieces left vs {rules[i].penalty_left}")
            refs[i] = E.deal(ref, PieceType(picks[i] + 1))
    mask, shape = torch.tensor(alive, device=b.device), torch.tensor(picks, device=b.device)
    b = V.deal(b, shape + 1, mask)
    started = pen.record(shape, mask).cpu().tolist()
    nxt = V.queue_at(b, b.next_index).cpu().tolist()
    after = V.queue_at(b, b.next_index + 1).cpu().tolist()
    for i, ref in enumerate(refs):
        if alive[i]:
            if started[i] != rules[i].record(picks[i]):
                raise AssertionError(f"{where} game {i}: penalty start differs")
            stats["penalties"] += started[i]
            want = [int(t) for t in ref.queue[ref.next_index:]]
            if want != [nxt[i], after[i]][:len(want)] or len(want) != 1 + first_hold[i]:
                raise AssertionError(f"{where} game {i}: queue {[nxt[i], after[i]]} vs {want}")
    return b


def run(games: int, pieces: int, device: str = "cpu", seed: int = 0, chunk: int = 1000, dealt: bool = False) -> dict:
    r = random.Random(seed)
    stats = dict(games=0, steps=0, placements=0, lines=0, quads=0, tspins=0, perfect_clears=0,
                 zen_clears=0, won=0, lost=0)
    if dealt:
        stats |= dict(penalties=0, first_holds=0)
    t0 = time.perf_counter()
    for start in range(0, games, chunk):
        rules = [random_rules(r) for _ in range(min(chunk, games - start))]
        if dealt:
            rules = [replace(rl, opening=()) for rl in rules]
        refs = [E.new_game(rl) for rl in rules]
        b = V.reset(rules, device)
        if dealt:
            refs = [E.start_dealt(ref) for ref in refs]
            b = V.start_dealt(b)
            cfg = PenaltyConfig()
            pen, ref_pen = PenaltyRules(b.n, cfg, device), [PenaltyRule() for _ in refs]
        policy = [r.randrange(3) for _ in rules]  # 0 random, 1 greedy, 2 greedy with 10% random
        gen = torch.Generator(device=b.device).manual_seed(seed + start)
        for p in range(pieces):
            _check(refs, b, f"chunk {start} piece {p}")
            if dealt and p > 0:
                b = _deal(r, refs, ref_pen, b, pen, stats, f"chunk {start} piece {p}")
            s, after = V.afterstates(b)
            values = heuristic(after, b, s.valid)
            noise = torch.rand(values.shape, generator=gen, device=b.device) * 1e-3  # random tie-break
            greedy = (values + noise).argmax(1).cpu()
            valid = s.valid.cpu()
            cpu = {k: getattr(s, k).cpu() for k in ("hold", "rot", "x", "y", "last_rot", "last_kick")}
            actions = []
            for i, ref in enumerate(refs):
                if ref.outcome is not None:
                    actions.append(0)
                    continue
                pls = PL.hard_drop_placements(ref)
                idx = valid[i].nonzero().flatten().tolist()
                if len(idx) != len(pls):
                    raise AssertionError(f"game {start + i} piece {p}: {len(idx)} slots vs {len(pls)} placements")
                for slot, pl in zip(idx, pls):
                    got = (int(cpu["hold"][i, slot]), int(cpu["rot"][i, slot]), int(cpu["x"][i, slot]),
                           int(cpu["y"][i, slot]), bool(cpu["last_rot"][i, slot]), int(cpu["last_kick"][i, slot]))
                    want = (int(pl.hold), pl.piece.rot, pl.piece.x, pl.piece.y, pl.last_was_rotation, pl.last_kick)
                    if got != want:
                        raise AssertionError(f"game {start + i} piece {p} slot {slot}: {got} vs {want}")
                if policy[i] == 0 or (policy[i] == 2 and r.random() < 0.1):
                    j = r.randrange(len(pls))
                else:
                    j = idx.index(int(greedy[i]))
                actions.append(idx[j])
                refs[i] = PL.afterstate(ref, pls[j]).state
                if dealt:
                    stats["first_holds"] += ref.hold is None and pls[j].hold
                stats["steps"] += 1
                stats["placements"] += len(pls)
            b = V.step(b, torch.tensor(actions, device=b.device), s)
            if all(ref.outcome is not None for ref in refs):
                break
        _check(refs, b, f"chunk {start} end")
        for ref in refs:
            stats["games"] += 1
            stats["lines"] += ref.lines
            stats["quads"] += ref.quads
            stats["tspins"] += ref.tspins
            stats["perfect_clears"] += ref.perfect_clears
            stats["zen_clears"] += ref.zen_clears
            code = E.outcome_code(ref.outcome)
            stats["won"] += code == 1
            stats["lost"] += code >= 10
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    return stats


def _check(refs: list[E.GameState], b: V.Batch, where: str) -> None:
    got = _vec_fields(b).cpu()
    want = torch.tensor([_ref_fields(s) for s in refs], dtype=torch.int64)
    bad = (got != want).any(1).nonzero().flatten()
    if len(bad):
        i = int(bad[0])
        raise AssertionError(f"{where}, game {i}: fields {got[i].tolist()} vs {want[i].tolist()}")
    boards = b.board.cpu().view(b.n, -1)
    want_boards = torch.tensor([s.board for s in refs], dtype=torch.int8)
    bad = (boards != want_boards).any(1).nonzero().flatten()
    if len(bad):
        raise AssertionError(f"{where}, game {int(bad[0])}: boards differ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--pieces", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--dealt", action="store_true", help="writable queue and penalty rule (Adversary mode)")
    args = ap.parse_args()
    print(run(args.games, args.pieces, args.device, args.seed, args.chunk, args.dealt))


if __name__ == "__main__":
    main()
