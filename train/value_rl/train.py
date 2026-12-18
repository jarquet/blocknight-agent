"""TD training of the afterstate value network on the batched sim (ADR 0004).

Every step, each of N games enumerates its valid placements, locks each one (env.valid_afterstates),
and scores them as q(a) = lines(a) + gamma * (1 - topped_out(a)) * V_target(afterstate(a)).
That one forward pass serves two purposes:

* Acting: greedy on q, with epsilon exploration, then phone-like noise that the agent does not choose:
  a random placement (misplay), or the chosen placement one column off.
* Learning: the previous afterstate of each game gets the target
  y = (1 - p) * max_a q(a) + p * mean_a q(a), where p is that game's misplay rate. So the value
  accounts for the noise it will face. (afterstate, y) pairs go into a replay buffer, and the online
  network regresses on them. The target network tracks the online one by Polyak averaging
  (target_tau per update), or by a hard copy every `target_sync` updates when target_tau is 0.

Fitted TD on this game is noisy: a policy can be strong at one checkpoint and weaker a few thousand steps
later. So every `val_every` steps the trainer plays `val_games` validation games at the hardest misplay
level and keeps the best network as best.pt. Validation seeds are drawn from the training seed stream's
own generator, never from the evaluation seeds (asserted).

Observation noise (misread cells) flips cells of the boards the network scores. For speed, a single
pass serves both acting and targets, so the targets carry the same mild noise. The stored training
inputs stay clean.

    python -m train.value_rl.train --config train/configs/value_small.json

Marathon points (`"mode": "marathon", "reward": "points"`): games are Marathon from level 1, a top-out is
terminal, and the reward is points / (100 x level): 1 for a single, 3, 5, 8 for a Tetris, x1.5 back-to-back,
plus combo bonuses. `"context": 18` adds back-to-back and the combo count to the network's inputs, since they
change what the next clear is worth. Validation then scores mean points, scaled by survival at a milder
noise level.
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

from eval.harness import eval_seeds, marathon_rules, play, step_reward, value_policy_from_net, zen_rules
from sim.reference.rng import to_i64
from sim.vectorized import env as V

from .model import ROWS, ValueNet, encode, load_widened, param_bytes

DEFAULTS = dict(
    name="value_small", envs=1024, steps=200_000, gamma=0.99, lr=3e-4, batch=1024,
    updates_per_step=1, buffer=2_000_000, warmup=50_000, target_sync=2000, target_tau=0.0,
    val_every=5000, val_games=64, val_cap=3000,
    piece_reward=0.0, eps_start=0.1, eps_end=0.005, eps_decay_steps=50_000,
    misplay=[0.0, 0.05, 0.1], col_off=0.0, misread=0.0,
    channels=32, hidden=128, log_every=500, save_every=10_000, seed=0, device="cuda",
    mode="zen", reward="lines", context=16, val_misplay=None,
)


class Buffer:
    def __init__(self, size: int, device: torch.device, context: int):
        self.board = torch.zeros(size, ROWS, V.W, dtype=torch.bool, device=device)
        self.ctx = torch.zeros(size, context, dtype=torch.float16, device=device)
        self.y = torch.zeros(size, device=device)
        self.size, self.pos, self.full = size, 0, False

    def add(self, board: torch.Tensor, ctx: torch.Tensor, y: torch.Tensor) -> None:
        n = board.shape[0]
        idx = (torch.arange(n, device=board.device) + self.pos) % self.size
        self.board[idx], self.ctx[idx], self.y[idx] = board.squeeze(1).bool(), ctx.half(), y
        self.full |= self.pos + n >= self.size
        self.pos = (self.pos + n) % self.size

    def __len__(self) -> int:
        return self.size if self.full else self.pos

    def sample(self, n: int, gen: torch.Generator):
        idx = torch.randint(0, len(self), (n,), device=self.y.device, generator=gen)
        return self.board[idx].unsqueeze(1).float(), self.ctx[idx].float(), self.y[idx]


PAD = 8192


@torch.no_grad()
def score(net: torch.nn.Module, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
    """V for a variable number of boards. Pads to a multiple of PAD so cuDNN sees few distinct shapes
    (with cudnn.benchmark on, every new shape triggers a slow autotune)."""
    k = board.shape[0]
    kp = -(-k // PAD) * PAD
    if kp != k:
        board = torch.cat([board, board.new_zeros(kp - k, *board.shape[1:])])
        ctx = torch.cat([ctx, ctx.new_zeros(kp - k, ctx.shape[1])])
    with torch.autocast(board.device.type, dtype=torch.bfloat16, enabled=board.device.type == "cuda"):
        v = net(board.contiguous(memory_format=torch.channels_last), ctx).float()
    return v[:k]


def column_off(slot: torch.Tensor, valid: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """The same hold and rotation sequence, one column left or right (if that slot is valid)."""
    xi = slot % V.NX
    sign = torch.where(torch.rand(slot.shape, generator=gen, device=slot.device) < 0.5, -1, 1)
    cand = slot + sign
    ok = (xi + sign >= 0) & (xi + sign < V.NX)
    ok &= valid.gather(1, cand.clamp(0, V.A - 1).unsqueeze(1)).squeeze(1)
    return torch.where(ok, cand, slot)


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
    seed_rng = random.Random(0x5EED_0000 + cfg["seed"])
    new_seeds = lambda k: [to_i64(seed_rng.getrandbits(64)) for _ in range(k)]  # noqa: E731

    def gpu_seeds(k: int) -> torch.Tensor:
        """Fresh random 64-bit game seeds on the device (collision with the 100 eval seeds: ~2^-57)."""
        hi = torch.randint(-(2**31), 2**31, (k,), generator=gen, device=device, dtype=torch.int64)
        lo = torch.randint(0, 2**32, (k,), generator=gen, device=device, dtype=torch.int64)
        return (hi << 32) | lo

    torch.backends.cudnn.benchmark = True
    ctx_n = cfg["context"]
    rules_fn = marathon_rules if cfg["mode"] == "marathon" else zen_rules
    net = ValueNet(cfg["channels"], cfg["hidden"], ctx_n).to(device).to(memory_format=torch.channels_last)
    if cfg.get("init"):  # fine-tune from an earlier checkpoint (a smaller context is widened with zeros)
        load_widened(net, torch.load(cfg["init"], map_location=device, weights_only=False)["model"])
    target = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    buf = Buffer(cfg["buffer"], device, ctx_n)
    print(f"value net: {param_bytes(net) / 1e6:.2f} MB fp32", flush=True)

    val_seeds = new_seeds(cfg["val_games"])
    assert not set(val_seeds) & set(eval_seeds(1000)), "validation seeds overlap the evaluation seeds"
    best_val = float("-inf")
    n = cfg["envs"]
    b = V.reset(rules_fn(new_seeds(n)), device)  # initial games; restarts use reset_rows (same rules)
    levels = torch.tensor(cfg["misplay"], device=device)
    p_env = levels[torch.arange(n, device=device) % len(levels)]
    prev_board = torch.zeros(n, 1, ROWS, V.W, device=device)
    prev_ctx = torch.zeros(n, ctx_n, device=device)
    prev_ok = torch.zeros(n, dtype=torch.bool, device=device)
    ep_lines = torch.zeros(n, device=device)
    ep_pieces = torch.zeros(n, device=device)
    ep_reward = torch.zeros(n, device=device)
    level_of = torch.arange(n, device=device) % len(levels)
    # Recent finished episodes per misplay level: exponential moving sums (on device, no syncs).
    fin_count = torch.zeros(len(levels), device=device)
    fin_lines = torch.zeros(len(levels), device=device)
    fin_pieces = torch.zeros(len(levels), device=device)
    fin_reward = torch.zeros(len(levels), device=device)
    episodes = torch.zeros((), device=device)
    updates, losses = 0, []
    t0 = time.perf_counter()
    log = (run_dir / "log.jsonl").open("a")

    for step in range(1, cfg["steps"] + 1):
        s, aft = V.valid_afterstates(b)
        game = aft.game
        board, ctx = encode(aft.after, ctx_n)
        gained = (aft.after.lines - b.lines[game]).float()
        reward = step_reward(b, aft, cfg["reward"]) + cfg["piece_reward"]
        done = (aft.after.zen_clears > b.zen_clears[game]) | (aft.after.outcome >= 10)
        seen = board
        if cfg["misread"] > 0:  # what the agent believes it sees
            flip = torch.rand(board.shape, generator=gen, device=device) < cfg["misread"]
            seen = torch.where(flip, 1 - board, board)
        v = score(target, seen, ctx)
        q = reward + cfg["gamma"] * (~done).float() * v
        q_act = q

        # Targets for the previous afterstates: noise-aware expectation over this step's choices.
        qmax = torch.full((n,), -1e9, device=device).scatter_reduce(0, game, q, "amax")
        qsum = torch.zeros(n, device=device).index_add_(0, game, q)
        cnt = torch.zeros(n, device=device).index_add_(0, game, torch.ones_like(q))
        y = (1 - p_env) * qmax + p_env * qsum / cnt.clamp(min=1)
        if bool(prev_ok.any()):
            buf.add(prev_board[prev_ok], prev_ctx[prev_ok], y[prev_ok])

        # Act: greedy, epsilon exploration, then phone-like noise.
        dense = torch.full(s.valid.shape, -1e9, device=device)
        dense[game, aft.slot] = q_act
        action = dense.argmax(1)
        eps = cfg["eps_end"] + (cfg["eps_start"] - cfg["eps_end"]) * max(0.0, 1 - step / cfg["eps_decay_steps"])
        rnd = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid, -1).argmax(1)
        u = torch.rand(n, generator=gen, device=device)
        action = torch.where(u < eps + p_env, rnd, action)
        if cfg["col_off"] > 0:
            off = torch.rand(n, generator=gen, device=device) < cfg["col_off"]
            action = torch.where(off, column_off(action, s.valid, gen), action)

        # Remember the chosen afterstate (its target arrives next step).
        k_of = torch.full(s.valid.shape, -1, dtype=torch.int64, device=device)
        k_of[game, aft.slot] = torch.arange(len(game), device=device)
        k = k_of.gather(1, action.unsqueeze(1)).squeeze(1)
        prev_board, prev_ctx = board[k], ctx[k]
        chosen_done = done[k]
        prev_ok = ~chosen_done
        ep_lines += gained[k]
        ep_reward += reward[k] - cfg["piece_reward"]
        ep_pieces += 1
        b = V.step(b, action, s)

        # Finished games: fold into the per-level moving stats, then restart them in place.
        d = chosen_done.float()
        decay = 0.999
        fin_count.mul_(decay).index_add_(0, level_of, d)
        fin_lines.mul_(decay).index_add_(0, level_of, d * ep_lines)
        fin_pieces.mul_(decay).index_add_(0, level_of, d * ep_pieces)
        fin_reward.mul_(decay).index_add_(0, level_of, d * ep_reward)
        episodes += d.sum()
        b = V.reset_rows(b, chosen_done, gpu_seeds(n))
        ep_lines = ep_lines * (1 - d)
        ep_pieces = ep_pieces * (1 - d)
        ep_reward = ep_reward * (1 - d)

        # Learn.
        if len(buf) >= cfg["warmup"]:
            for _ in range(cfg["updates_per_step"]):
                xb, xc, yt = buf.sample(cfg["batch"], gen)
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
                if cfg["target_tau"] > 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), cfg["target_tau"])
                elif updates % cfg["target_sync"] == 0:
                    target.load_state_dict(net.state_dict())

        if step % cfg["log_every"] == 0:
            entry = {"step": step, "updates": updates, "buffer": len(buf), "eps": round(eps, 4),
                     "loss": round(float(torch.stack(losses).mean()), 4) if losses else None,
                     "v_mean": round(float(v.mean()), 3),
                     "episodes": int(episodes), "steps_per_s": round(step / (time.perf_counter() - t0), 1)}
            for i, p in enumerate(cfg["misplay"]):
                c = float(fin_count[i])
                entry[f"lines@{p}"] = round(float(fin_lines[i]) / c, 1) if c > 0.5 else None
                entry[f"pieces@{p}"] = round(float(fin_pieces[i]) / c, 1) if c > 0.5 else None
                if cfg["reward"] == "points":
                    entry[f"reward@{p}"] = round(float(fin_reward[i]) / c, 1) if c > 0.5 else None
            # Games still running count too: report the mean length of current episodes.
            entry["alive_pieces_mean"] = float(ep_pieces.mean())
            if cfg["reward"] == "points":  # line-equivalents per line: 1 = all singles, 2 = all Tetrises
                entry["alive_reward_per_line"] = round(float(ep_reward.sum() / ep_lines.sum().clamp(min=1)), 3)
            losses = []
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
        if cfg["val_every"] and step % cfg["val_every"] == 0 and updates > 0:
            net.eval()
            pol = value_policy_from_net(net, cfg["gamma"], reward_kind=cfg["reward"])
            vm = cfg["val_misplay"] if cfg["val_misplay"] is not None else max(cfg["misplay"])
            res = play(pol, val_seeds, cfg["val_cap"], device, misplay=vm, noise_seed=step, rules=rules_fn)
            val = sum(res["lines"]) / len(res["lines"])
            entry = {"step": step, "val_lines": round(val, 1), "val_capped": sum(res["capped"])}
            if cfg["reward"] == "points":
                val = sum(res["score"]) / len(res["score"])
                entry["val_score"] = round(val)
                entry["val_points_per_line"] = round(val / max(1, sum(res["lines"]) / len(res["lines"])), 1)
            if cfg.get("val_survival_misplay"):  # also require survival at a milder noise level
                res2 = play(pol, val_seeds, cfg["val_cap"], device, misplay=cfg["val_survival_misplay"],
                            noise_seed=step + 1, rules=rules_fn)
                lost = len(res2["capped"]) - sum(res2["capped"])
                entry["val_lost_at_mild"] = lost
                if cfg["reward"] == "points":  # points only count if the agent also survives
                    val *= (1 - lost / len(res2["capped"])) ** 2
                else:
                    val -= cfg["val_cap"] * lost  # a lost game at mild noise outweighs any line gain
            net.train()
            entry["score"] = round(val, 1)
            entry["best"] = round(max(best_val, val), 1)
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if val > best_val:
                best_val = val
                torch.save({"model": net.state_dict(), "config": cfg, "step": step, "updates": updates,
                            "val_lines": val}, run_dir / "best.pt")
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            ckpt = {"model": net.state_dict(), "config": cfg, "step": step, "updates": updates}
            torch.save(ckpt, run_dir / f"ckpt_{step:07d}.pt")
            torch.save(ckpt, run_dir / "latest.pt")


if __name__ == "__main__":
    main()
