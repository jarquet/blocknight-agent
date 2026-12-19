"""TD training of a value network that builds the Zen marquee (ADR 0010), on the batched GPU sim.

Same scheme as train/value_rl/train.py (afterstate values, greedy targets, replay, Polyak target net),
with three differences:

* The network sees two planes: the board's occupancy and the target (where the tape wants cells
  filled) for rows 0..23, aligned with the game's Zen clears. Each game starts at a random point of
  the tape, so the network learns the whole message, not one opening.
* The reward scores each placed cell: +1 on a letter-band cell that should be filled, +MARGIN on a
  margin cell, -GAP on any cell that should stay empty. When a Zen clear scrolls the bottom 10 rows
  away, every band cell there that is still empty costs -MISSING. A full row (which can only happen
  after a gap was filled in the rail) costs -CLEARED: it shifts the text out of step.
* Zen never ends, so games are restarted at random (truncation: those transitions store no target).

Validation plays `val_games` games of `val_pieces` pieces greedily and keeps the network with the best
share of letter-band cells right in the rows that scrolled away.

    python -m train.marquee.train --config train/configs/marquee.json
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

from eval.harness import zen_rules
from sim.reference import engine as E
from sim.reference.rng import to_i64
from sim.vectorized import env as V
from train.value_rl.model import ROWS, ValueNet, encode, param_bytes
from train.value_rl.train import PAD

from .font import TEXT_TOP, Tape

DEFAULTS = dict(
    name="marquee", envs=1024, steps=300_000, gamma=0.97, lr=3e-4, batch=1024, updates_per_step=1,
    buffer=2_000_000, warmup=50_000, target_tau=0.002, eps_start=0.1, eps_end=0.01, eps_decay_steps=60_000,
    channels=32, hidden=128, context=16, restart_prob=0.002, spacing=3,
    margin=0.25, gap=4.0, missing=1.0, cleared=10.0,
    val_every=5000, val_games=64, val_pieces=400, log_every=500, save_every=10_000, seed=0, device="cuda",
)
BAND = slice(TEXT_TOP, TEXT_TOP + 5)


class Target:
    """The tape as a (L, 10) bool tensor; rows for a game are offset by its phase and Zen clears."""

    def __init__(self, spacing: int, device):
        self.rows = torch.tensor(Tape(spacing=spacing).rows, dtype=torch.bool, device=device)
        self.len = self.rows.shape[0]

    def window(self, phase: torch.Tensor, zen_clears: torch.Tensor, rows: int = ROWS) -> torch.Tensor:
        y = torch.arange(rows, device=phase.device)
        idx = (phase.unsqueeze(1) + E.ZEN_CLEAR_ROWS * zen_clears.unsqueeze(1) + y) % self.len
        return self.rows[idx]  # (N, rows, 10)


def planes(after: V.Batch, target: torch.Tensor, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    board, ctx = encode(after, context)
    return torch.cat([board, target.unsqueeze(1).float()], 1), ctx


def rewards(cfg: dict, tgt: Target, phase: torch.Tensor, pre: V.Batch, after: V.Batch) -> torch.Tensor:
    """Reward of each afterstate, from the piece's cells and (on a Zen clear) the rows scrolled away."""
    cx, cy = V._cells(pre.piece, pre.rot, pre.x, pre.y)  # (K, 4)
    want = tgt.window(phase, pre.zen_clears, V.H)  # in the pre-lock frame
    k = torch.arange(len(cx), device=cx.device).unsqueeze(1)
    inside = (cy >= 0) & (cy < V.H)
    w = want[k, cy.clamp(0, V.H - 1), cx.clamp(0, V.W - 1)] & inside
    band = (cx >= BAND.start) & (cx < BAND.stop)
    r = (w & band).sum(1) + cfg["margin"] * (w & ~band).sum(1) - cfg["gap"] * (~w & inside).sum(1)
    # Zen clear: the bottom 10 rows of the locked board scroll away.
    scrolled = after.zen_clears > pre.zen_clears
    if bool(scrolled.any()):
        occ = pre.board != 0
        occ = occ.clone()
        occ[k.expand_as(cx), cy.clamp(0, V.H - 1), cx.clamp(0, V.W - 1)] |= inside
        bottom = want[:, :E.ZEN_CLEAR_ROWS, BAND] & ~occ[:, :E.ZEN_CLEAR_ROWS, BAND]
        r = r - cfg["missing"] * scrolled.float() * bottom.flatten(1).sum(1)
    r = r - cfg["cleared"] * (after.lines - pre.lines).float()
    return r.float()


@torch.no_grad()
def score(net, board, ctx):
    k = board.shape[0]
    kp = -(-k // PAD) * PAD
    if kp != k:
        board = torch.cat([board, board.new_zeros(kp - k, *board.shape[1:])])
        ctx = torch.cat([ctx, ctx.new_zeros(kp - k, ctx.shape[1])])
    with torch.autocast(board.device.type, dtype=torch.bfloat16, enabled=board.device.type == "cuda"):
        v = net(board.contiguous(memory_format=torch.channels_last), ctx).float()
    return v[:k]


@torch.no_grad()
def validate(net, cfg, tgt: Target, seeds: list[int], device) -> dict:
    """Greedy games: the share of letter-band cells right in rows that scrolled away."""
    n = len(seeds)
    b = V.reset(zen_rules(seeds), device)
    phase = torch.arange(n, device=device) * (tgt.len // n) % tgt.len
    good = torch.zeros(n, device=device)
    total = torch.zeros(n, device=device)
    wrong = torch.zeros(n, device=device)
    for _ in range(cfg["val_pieces"]):
        s, aft = V.valid_afterstates(b)
        g = aft.game
        board, ctx = planes(aft.after, tgt.window(phase[g], aft.after.zen_clears), cfg["context"])
        q = rewards(cfg, tgt, phase[g], aft.pre, aft.after) + cfg["gamma"] * score(net, board, ctx)
        dense = torch.full(s.valid.shape, -1e9, device=device)
        dense[g, aft.slot] = q
        action = dense.argmax(1)
        before = b
        b = V.step(b, action, s)
        # Score the rows that scrolled away (in the pre-clear frame).
        scrolled = b.zen_clears > before.zen_clears
        if bool(scrolled.any()):
            k_of = torch.full(s.valid.shape, -1, dtype=torch.int64, device=device)
            k_of[g, aft.slot] = torch.arange(len(g), device=device)
            k = k_of.gather(1, action.unsqueeze(1)).squeeze(1)
            pre = aft.pre.take(k)
            cx, cy = V._cells(pre.piece, pre.rot, pre.x, pre.y)
            occ = (pre.board != 0).clone()
            rows = torch.arange(n, device=device).unsqueeze(1).expand_as(cx)
            occ[rows, cy.clamp(0, V.H - 1), cx.clamp(0, V.W - 1)] = True
            want = tgt.window(phase, before.zen_clears, E.ZEN_CLEAR_ROWS)[:, :, BAND]
            have = occ[:, :E.ZEN_CLEAR_ROWS, BAND]
            m = scrolled.float()
            good += m * (want == have).flatten(1).sum(1)
            wrong += m * (have & ~want).flatten(1).sum(1)
            total += m * want.numel() / n
    acc = float(good.sum() / total.sum().clamp(min=1))
    return {"val_band": round(acc, 4), "val_wrong_per_game": round(float(wrong.mean()), 2),
            "val_scrolls": round(float(b.zen_clears.float().mean()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--envs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    cfg = DEFAULTS | json.loads(Path(args.config).read_text())
    for k in ("steps", "envs", "device"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    run_dir = Path(args.out) / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    train(cfg, run_dir)


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    seed_rng = random.Random(0x3A9_0000 + cfg["seed"])
    new_seeds = lambda k: [to_i64(seed_rng.getrandbits(64)) for _ in range(k)]  # noqa: E731

    def gpu_seeds(k: int) -> torch.Tensor:
        hi = torch.randint(-(2**31), 2**31, (k,), generator=gen, device=device, dtype=torch.int64)
        lo = torch.randint(0, 2**32, (k,), generator=gen, device=device, dtype=torch.int64)
        return (hi << 32) | lo

    torch.backends.cudnn.benchmark = device.type == "cuda"
    tgt = Target(cfg["spacing"], device)
    ctx_n = cfg["context"]
    net = ValueNet(cfg["channels"], cfg["hidden"], ctx_n, planes=2).to(device).to(memory_format=torch.channels_last)
    target_net = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    size = cfg["buffer"]
    buf_board = torch.zeros(size, 2, ROWS, V.W, dtype=torch.bool, device=device)
    buf_ctx = torch.zeros(size, ctx_n, dtype=torch.float16, device=device)
    buf_y = torch.zeros(size, device=device)
    pos, full = 0, False
    print(f"value net: {param_bytes(net) / 1e6:.2f} MB fp32, tape {tgt.len} rows", flush=True)

    val_seeds = new_seeds(cfg["val_games"])
    best_val = float("-inf")
    n = cfg["envs"]
    b = V.reset(zen_rules(new_seeds(n)), device)
    phase = torch.randint(0, tgt.len, (n,), generator=gen, device=device)
    prev_board = torch.zeros(n, 2, ROWS, V.W, device=device)
    prev_ctx = torch.zeros(n, ctx_n, device=device)
    prev_ok = torch.zeros(n, dtype=torch.bool, device=device)
    ep_reward = torch.zeros(n, device=device)
    updates, losses, rsum = 0, [], []
    t0 = time.perf_counter()
    log = (run_dir / "log.jsonl").open("a")

    for step in range(1, cfg["steps"] + 1):
        s, aft = V.valid_afterstates(b)
        g = aft.game
        board, ctx = planes(aft.after, tgt.window(phase[g], aft.after.zen_clears), ctx_n)
        reward = rewards(cfg, tgt, phase[g], aft.pre, aft.after)
        done = aft.after.outcome >= 10  # only a hold block-out ends a Zen game
        reward = reward - cfg["cleared"] * done.float()
        v = score(target_net, board, ctx)
        q = reward + cfg["gamma"] * (~done).float() * v

        qmax = torch.full((n,), -1e9, device=device).scatter_reduce(0, g, q, "amax")
        if bool(prev_ok.any()):
            k = int(prev_ok.sum())
            idx = (torch.arange(k, device=device) + pos) % size
            buf_board[idx] = prev_board[prev_ok].bool()
            buf_ctx[idx] = prev_ctx[prev_ok].half()
            buf_y[idx] = qmax[prev_ok]
            full |= pos + k >= size
            pos = (pos + k) % size

        dense = torch.full(s.valid.shape, -1e9, device=device)
        dense[g, aft.slot] = q
        action = dense.argmax(1)
        eps = cfg["eps_end"] + (cfg["eps_start"] - cfg["eps_end"]) * max(0.0, 1 - step / cfg["eps_decay_steps"])
        rnd = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid, -1).argmax(1)
        explore = torch.rand(n, generator=gen, device=device) < eps
        action = torch.where(explore, rnd, action)

        k_of = torch.full(s.valid.shape, -1, dtype=torch.int64, device=device)
        k_of[g, aft.slot] = torch.arange(len(g), device=device)
        k = k_of.gather(1, action.unsqueeze(1)).squeeze(1)
        prev_board, prev_ctx = board[k], ctx[k]
        ep_reward += reward[k]
        b = V.step(b, action, s)

        # Restart lost games, and a few others at random (truncation: no target for those).
        restart = done[k] | (torch.rand(n, generator=gen, device=device) < cfg["restart_prob"])
        prev_ok = ~restart
        b = V.reset_rows(b, restart, gpu_seeds(n))
        phase = torch.where(restart, torch.randint(0, tgt.len, (n,), generator=gen, device=device), phase)
        if step % 50 == 0:
            rsum.append(ep_reward.mean() / max(1, step))

        stored = size if full else pos
        if stored >= cfg["warmup"]:
            for _ in range(cfg["updates_per_step"]):
                i = torch.randint(0, stored, (cfg["batch"],), device=device, generator=gen)
                xb, xc, yt = buf_board[i].float(), buf_ctx[i].float(), buf_y[i]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = net(xb.contiguous(memory_format=torch.channels_last), xc).float()
                loss = Fn.smooth_l1_loss(pred, yt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                if updates % 50 == 0:
                    losses.append(loss.detach())
                updates += 1
                with torch.no_grad():
                    torch._foreach_lerp_(list(target_net.parameters()), list(net.parameters()), cfg["target_tau"])

        if step % cfg["log_every"] == 0:
            entry = {"step": step, "updates": updates, "buffer": stored, "eps": round(eps, 4),
                     "loss": round(float(torch.stack(losses).mean()), 4) if losses else None,
                     "v_mean": round(float(v.mean()), 3),
                     "reward_per_piece": round(float(ep_reward.mean()) / step, 3),
                     "steps_per_s": round(step / (time.perf_counter() - t0), 1)}
            losses = []
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
        if cfg["val_every"] and step % cfg["val_every"] == 0 and updates > 0:
            net.eval()
            res = validate(net, cfg, tgt, val_seeds, device)
            net.train()
            val = res["val_band"]
            entry = {"step": step, **res, "best": round(max(best_val, val), 4)}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if val > best_val:
                best_val = val
                torch.save({"model": net.state_dict(), "config": cfg, "step": step, "val_band": val}, run_dir / "best.pt")
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            torch.save({"model": net.state_dict(), "config": cfg, "step": step}, run_dir / "latest.pt")


if __name__ == "__main__":
    main()
