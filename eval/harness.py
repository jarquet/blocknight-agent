"""Evaluation harness: play a policy on a fixed seed set and report lines, pieces and survival.

Episode definition (ADR 0003): Block Night Zen at speed 1 with hold, played in step mode with
hard-drop placements. Zen never shows a game-over screen, so an episode ends at the first top-out:
a lock-out (Zen wipes the bottom 10 rows), a spawn block-out, or a hold-swap block-out. An episode
also ends at the piece cap, which is reported as "capped".

`--misplay p` replaces the policy's choice with a uniformly random legal placement with probability p,
a crude stand-in for the phone's input and parse failures. It makes survival finite, which gives the
weight tuning a signal once clean play never tops out.

    python -m eval.harness --weights train/baseline_cem/weights.json --games 100 --cap 10000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from sim.reference import engine as E
from sim.reference.rng import SplitMix64, to_i64
from sim.vectorized import env as V

Policy = Callable[[V.Batch, V.Slots, V.Afterstates, torch.Tensor], torch.Tensor]
EVAL_SEED_BASE = 0x7E7215_2026


def eval_seeds(n: int, base: int = EVAL_SEED_BASE) -> list[int]:
    """The fixed evaluation seeds: SplitMix64 mixes of base + i, as signed Longs."""
    return [to_i64(SplitMix64.mix(base + i)) for i in range(n)]


def zen_rules(seeds: list[int]) -> list[E.Rules]:
    return [E.Rules(mode=E.Mode.ZEN, speed_level=1, allow_hold=True, seed=s) for s in seeds]


def marathon_rules(seeds: list[int], level: int = 1) -> list[E.Rules]:
    """Free play Marathon from [level]: +1 level per 10 lines up to 15, no end; a top-out ends the game."""
    return [E.Rules(mode=E.Mode.MARATHON, speed_level=level, allow_hold=True, seed=s) for s in seeds]


def lock_level(b: V.Batch) -> torch.Tensor:
    """The level the next lock scores at (Engine: Marathon = start level + lines / 10, at most 15)."""
    return torch.where(b.mode == V.MARATHON, torch.clamp(b.speed + b.lines // 10, max=15), b.speed)


def step_reward(before: V.Batch, aft: V.Afterstates, kind: str) -> torch.Tensor:
    """Per-placement reward: lines cleared, or points / (100 x level), so a single is 1 and a Tetris 8 at
    any level (the level only scales points, and the phone's long games sit at level 15 anyway)."""
    g = aft.game
    if kind == "points":
        return (aft.after.score - before.score[g]).float() / (100.0 * lock_level(before)[g].float())
    return (aft.after.lines - before.lines[g]).float()


def play(policy: Policy, seeds: list[int], cap: int, device: str | torch.device = "cpu",
         env_ids: torch.Tensor | None = None, progress: bool = False, misplay: float = 0.0,
         noise_seed: int = 0, rules=zen_rules) -> dict[str, list[int]]:
    """Run one episode per seed. `policy(before, slots, after, ids)` returns (N,) slot indices, where
    ids are the original game indices of the rows (games are compacted as they end)."""
    device = torch.device(device)
    n = len(seeds)
    b = V.reset(rules(seeds), device)
    ids = torch.arange(n, device=device) if env_ids is None else env_ids.to(device)
    lines = torch.zeros(n, dtype=torch.int64)
    score = torch.zeros(n, dtype=torch.int64)
    pieces = torch.zeros(n, dtype=torch.int64)
    capped = torch.zeros(n, dtype=torch.bool)
    row = torch.arange(n, device=device)  # position of each live row in the output arrays
    gen = torch.Generator(device=device).manual_seed(noise_seed)
    t0 = time.perf_counter()
    for p in range(cap):
        s, aft = V.valid_afterstates(b)
        action = policy(b, s, aft, ids)
        if misplay > 0:
            u = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid, -1.0)
            flip = torch.rand(b.n, generator=gen, device=device) < misplay
            action = torch.where(flip, u.argmax(1), action)
        b = V.step(b, action, s)
        ended = (b.zen_clears > 0) | (b.outcome != 0)
        if p == cap - 1:
            capped[row[~ended].cpu()] = True
            ended = torch.ones_like(ended)
        if bool(ended.any()):
            done = ended.nonzero().flatten()
            # Lines and pieces before the top-out: the top-out placement itself counts as a piece.
            lines[row[done].cpu()] = b.lines[done].cpu()
            pieces[row[done].cpu()] = b.pieces[done].cpu()
            score[row[done].cpu()] = b.score[done].cpu()
            keep = (~ended).nonzero().flatten()
            if len(keep) == 0:
                break
            b, ids, row = b.take(keep), ids[keep], row[keep]
        if progress and p % 1000 == 0:
            print(f"  piece {p}: {b.n} games alive, {time.perf_counter() - t0:.0f}s", flush=True)
    return {"lines": lines.tolist(), "pieces": pieces.tolist(), "capped": capped.tolist(), "score": score.tolist()}


def summarize(result: dict[str, list[int]], cap: int) -> dict:
    lines, pieces = result["lines"], result["pieces"]
    points = sorted({0, *[cap * k // 10 for k in range(1, 11)]})
    survival = {p: sum(x >= p for x in pieces) / len(pieces) for p in points}
    return {
        "games": len(lines),
        "mean_lines": round(statistics.fmean(lines), 1),
        "median_lines": statistics.median(lines),
        "min_lines": min(lines),
        "mean_pieces": round(statistics.fmean(pieces), 1),
        "median_pieces": statistics.median(pieces),
        "capped": sum(result["capped"]),
        "survival_by_pieces": survival,
    }


def linear_policy(weights: torch.Tensor) -> Policy:
    """Greedy one-ply policy: argmax over valid slots of features @ w. weights (F,) or (games, F)."""
    from train.baseline_cem.features import afterstate_features  # noqa: PLC0415

    w_dev: dict = {}

    def act(before: V.Batch, s: V.Slots, aft: V.Afterstates, ids: torch.Tensor) -> torch.Tensor:
        f = afterstate_features(before, aft)  # (K, F)
        if f.device not in w_dev:
            w_dev[f.device] = weights.to(f.device)
        w = w_dev[f.device]
        w = w[ids[aft.game]] if w.dim() == 2 else w.unsqueeze(0)
        v = torch.full(s.valid.shape, float("-inf"), device=f.device)
        v[aft.game, aft.slot] = (f * w).sum(-1)
        return v.argmax(1)

    return act


def value_policy(checkpoint: str | Path, device: str | torch.device = "cpu", bf16: bool = True) -> Policy:
    """Greedy one-ply policy on a trained afterstate value net: argmax of lines + gamma * V."""
    from train.value_rl.model import ValueNet  # noqa: PLC0415

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    net = ValueNet(cfg["channels"], cfg["hidden"], cfg.get("context", 16)).to(device).eval()
    net.load_state_dict(ckpt["model"])
    return value_policy_from_net(net, cfg["gamma"], bf16, cfg.get("reward", "lines"))


def value_policy_from_net(net: torch.nn.Module, gamma: float, bf16: bool = True, reward_kind: str = "lines") -> Policy:
    from train.value_rl.model import encode  # noqa: PLC0415

    @torch.no_grad()
    def act(before: V.Batch, s: V.Slots, aft: V.Afterstates, ids: torch.Tensor) -> torch.Tensor:
        board, ctx = encode(aft.after, getattr(net, "context", 16))
        dev = board.device
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            v = net(board, ctx).float()
        reward = step_reward(before, aft, reward_kind)
        done = (aft.after.zen_clears > before.zen_clears[aft.game]) | (aft.after.outcome >= 10)
        q = reward + gamma * (~done).float() * v
        dense = torch.full(s.valid.shape, float("-inf"), device=dev)
        dense[aft.game, aft.slot] = q
        return dense.argmax(1)

    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="linear weights JSON")
    ap.add_argument("--checkpoint", help="value-net checkpoint (.pt)")
    ap.add_argument("--fp32", action="store_true", help="value net in full fp32, as on the phone (default bf16 on CUDA)")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--cap", type=int, default=10_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--misplay", type=float, default=0.0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.checkpoint:
        policy = value_policy(args.checkpoint, args.device, bf16=not args.fp32)
    else:
        policy = linear_policy(torch.tensor(json.loads(Path(args.weights).read_text())["weights"]))
    t0 = time.perf_counter()
    result = play(policy, eval_seeds(args.games), args.cap, args.device, progress=True, misplay=args.misplay)
    summary = summarize(result, args.cap) | {"seconds": round(time.perf_counter() - t0, 1),
                                             "weights": args.weights or args.checkpoint, "cap": args.cap, "misplay": args.misplay}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary | {"per_game": result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
