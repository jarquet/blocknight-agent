"""TD training of a value network that builds the Marquee Board message (ADR 0011).

The scheme of train/marquee/train.py (ADR 0010) on Marquee Board's simulator (sim.py): afterstate
values, greedy targets, replay, a Polyak target network, random restarts since the game never ends.
The network sees the board's occupancy and the target (where the tape wants filled cells) for rows
0..ROWS-1, and the next and held pieces. Rewards per placed cell: +1 on a letter-band cell that should
be filled, +MARGIN on a margin cell, -GAP on a cell that should stay empty; when topping out scrolls
the bottom 7 rows away, -MISSING for each band cell there still empty; -CLEARED for a full row.

    python -m train.marquee_board.train --config train/configs/marquee_board.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn
from torch import nn

from . import sim as S
from .font import HEIGHT, MESSAGE, SPACING, TEXT_TOP, Tape

ROWS = 44        # the 40 visible rows and the spawn rows above them
CONTEXT = 26     # next piece (12), hold (12 + empty), hold used
BAND = slice(TEXT_TOP, TEXT_TOP + HEIGHT)
PAD = 128

DEFAULTS = dict(
    name="marquee_board", envs=512, steps=200_000, gamma=0.98, lr=3e-4, batch=1024, updates_per_step=1,
    buffer=1_000_000, warmup=50_000, target_tau=0.002, eps_start=0.1, eps_end=0.01, eps_decay_steps=60_000,
    channels=32, hidden=256, restart_prob=0.002, spacing=SPACING,
    margin=0.25, gap=8.0, missing=2.0, cleared=10.0,
    frame=0,      # columns either side of the letters scored like letter cells: a filled frame, so on the phone
                  # a letter's edge does not run into the empty margin (ADR 0011)
    init=None,    # a checkpoint to start from
    val_every=5000, val_games=64, val_pieces=600, log_every=500, save_every=10_000, seed=0, device="cuda",
)


class MarqueeNet(nn.Module):
    """A small CNN over (occupancy, target) for rows 0..ROWS-1 of the 20-wide board, plus piece context."""

    def __init__(self, channels: int = 32, hidden: int = 256, context: int = CONTEXT, rows: int = ROWS,
                 width: int = S.W, planes: int = 2):
        super().__init__()
        c = channels
        self.context, self.rows, self.width, self.planes = context, rows, width, planes
        # Nothing runs at full resolution: on 44 x 20 boards and ~70 placements a move, full-size layers
        # would cost the phone (and training) several times as much. The first layer's 3 x 3 windows
        # still overlap, so every cell is seen.
        self.conv = nn.Sequential(
            nn.Conv2d(planes, 2 * c, 3, stride=2, padding=1), nn.ReLU(),  # 22 x 10
            nn.Conv2d(2 * c, 2 * c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.ReLU(),  # 11 x 5
        )
        h, w = -(-(-(-rows // 2)) // 2), -(-(-(-width // 2)) // 2)
        self.head = nn.Sequential(nn.Linear(2 * c * h * w + context, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, board: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(board).flatten(1), ctx], 1)).squeeze(1)


class Target:
    """The tape as an (L, 20) bool tensor; a game's rows are offset by its phase and its scrolls."""

    def __init__(self, spacing: int, device, message: str = MESSAGE):
        self.rows = torch.tensor(Tape(message, spacing).rows, dtype=torch.bool, device=device)
        self.len = self.rows.shape[0]

    def window(self, phase: torch.Tensor, zen_clears: torch.Tensor, rows: int = ROWS) -> torch.Tensor:
        y = torch.arange(rows, device=phase.device)
        return self.rows[(phase.unsqueeze(1) + S.CLEAR_ROWS * zen_clears.unsqueeze(1) + y) % self.len]


def encode(after: S.Batch, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    board = torch.stack([after.board[:, :ROWS], target], 1).float()
    ctx = torch.zeros(after.n, CONTEXT, device=after.device)
    k = torch.arange(after.n, device=after.device)
    ctx[k, after.piece] = 1.0
    ctx[k, 12 + after.hold] = 1.0
    ctx[:, 25] = after.hold_used.float()
    return board, ctx


def band(cfg: dict) -> slice:
    """The columns rewarded as the message: the letters and, with cfg["frame"], a frame either side."""
    return slice(TEXT_TOP - cfg.get("frame", 0), TEXT_TOP + HEIGHT + cfg.get("frame", 0))


def rewards(cfg: dict, tgt: Target, phase: torch.Tensor, pre: S.Batch, after: S.Batch) -> torch.Tensor:
    BAND = band(cfg)
    cx, cy, ok = S.cells(pre.piece, pre.rot, pre.x, pre.y)
    want = tgt.window(phase, pre.zen_clears, S.H)
    k = torch.arange(pre.n, device=cx.device).unsqueeze(1).expand_as(cx)
    inside = ok & (cy >= 0) & (cy < S.H) & (cx >= 0) & (cx < S.W)
    w = want[k, cy.clamp(0, S.H - 1), cx.clamp(0, S.W - 1)] & inside
    letters = (cx >= BAND.start) & (cx < BAND.stop)
    r = (w & letters).sum(1) + cfg["margin"] * (w & ~letters).sum(1) - cfg["gap"] * (~w & inside).sum(1)
    scrolled = after.zen_clears > pre.zen_clears
    if bool(scrolled.any()):
        occ = pre.board.clone()
        occ[k[inside], cy[inside], cx[inside]] = True
        bottom = want[:, :S.CLEAR_ROWS, BAND] & ~occ[:, :S.CLEAR_ROWS, BAND]
        r = r - cfg["missing"] * scrolled.float() * bottom.flatten(1).sum(1)
    return (r - cfg["cleared"] * (after.lines - pre.lines)).float()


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


def choose(aft: S.Afterstates, q: torch.Tensor, n: int) -> torch.Tensor:
    """Per game, the index into aft of the afterstate with the highest q."""
    best = torch.full((n,), -1e30, device=q.device).scatter_reduce(0, aft.game, q, "amax")
    hit = q >= best[aft.game]
    pick = torch.full((n,), -1, dtype=torch.int64, device=q.device)
    pick.scatter_reduce_(0, aft.game[hit], torch.arange(len(q), device=q.device)[hit], "amax")
    return pick


@torch.no_grad()
def validate(net, cfg, tgt: Target, seeds: torch.Tensor) -> dict:
    """Greedy games: the share of band cells (letters and frame) right in the rows that scrolled away."""
    BAND = band(cfg)
    n = len(seeds)
    d = seeds.device
    b = S.reset(seeds)
    phase = torch.arange(n, device=d) * (tgt.len // n) % tgt.len
    good = torch.zeros(n, device=d)
    total = torch.zeros(n, device=d)
    wrong = torch.zeros(n, device=d)
    for _ in range(cfg["val_pieces"]):
        aft = S.afterstates(b)
        g = aft.game
        board, ctx = encode(aft.after, tgt.window(phase[g], aft.after.zen_clears))
        q = rewards(cfg, tgt, phase[g], aft.pre, aft.after) + cfg["gamma"] * score(net, board, ctx)
        pick = choose(aft, q, n)
        live = pick >= 0
        pre = aft.pre.take(pick.clamp(min=0))
        before = b
        b = S.where(live, aft.after.take(pick.clamp(min=0)), b)
        scrolled = live & (b.zen_clears > before.zen_clears)
        if bool(scrolled.any()):
            cx, cy, ok = S.cells(pre.piece, pre.rot, pre.x, pre.y)
            occ = pre.board.clone()
            k = torch.arange(n, device=d).unsqueeze(1).expand_as(cx)
            inside = ok & (cy >= 0) & (cy < S.H)
            occ[k[inside], cy[inside], cx[inside]] = True
            want = tgt.window(phase, before.zen_clears, S.CLEAR_ROWS)[:, :, BAND]
            have = occ[:, :S.CLEAR_ROWS, BAND]
            m = scrolled.float()
            good += m * (want == have).flatten(1).sum(1)
            wrong += m * (have & ~want).flatten(1).sum(1)
            total += m * want[0].numel()
    return {"val_band": round(float(good.sum() / total.sum().clamp(min=1)), 4),
            "val_wrong_per_game": round(float(wrong.mean()), 2),
            "val_scrolls": round(float(b.zen_clears.float().mean()), 1)}


def random_seeds(k: int, gen: torch.Generator, device) -> torch.Tensor:
    hi = torch.randint(-(2**31), 2**31, (k,), generator=gen, device=device, dtype=torch.int64)
    lo = torch.randint(0, 2**32, (k,), generator=gen, device=device, dtype=torch.int64)
    return (hi << 32) | lo


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = device.type == "cuda"
    tgt = Target(cfg["spacing"], device, cfg.get("message", MESSAGE))
    net = MarqueeNet(cfg["channels"], cfg["hidden"]).to(device).to(memory_format=torch.channels_last)
    if cfg.get("init"):
        net.load_state_dict(torch.load(cfg["init"], map_location=device, weights_only=False)["model"])
        print("started from", cfg["init"], flush=True)
    target_net = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    size = cfg["buffer"]
    buf_board = torch.zeros(size, 2, ROWS, S.W, dtype=torch.bool, device=device)
    buf_ctx = torch.zeros(size, CONTEXT, dtype=torch.bool, device=device)
    buf_y = torch.zeros(size, device=device)
    pos, full = 0, False
    print(f"value net: {sum(p.numel() for p in net.parameters()) * 4 / 1e6:.2f} MB fp32, tape {tgt.len} rows",
          flush=True)

    val_seeds = random_seeds(cfg["val_games"], torch.Generator(device=device).manual_seed(12345), device)
    best_val = float("-inf")
    n = cfg["envs"]
    b = S.reset(random_seeds(n, gen, device))
    phase = torch.randint(0, tgt.len, (n,), generator=gen, device=device)
    prev_board = torch.zeros(n, 2, ROWS, S.W, device=device)
    prev_ctx = torch.zeros(n, CONTEXT, device=device)
    prev_ok = torch.zeros(n, dtype=torch.bool, device=device)
    ep_reward = torch.zeros(n, device=device)
    updates, losses = 0, []
    t0 = time.perf_counter()
    log = (run_dir / "log.jsonl").open("a")

    for step in range(1, cfg["steps"] + 1):
        aft = S.afterstates(b)
        g = aft.game
        board, ctx = encode(aft.after, tgt.window(phase[g], aft.after.zen_clears))
        reward = rewards(cfg, tgt, phase[g], aft.pre, aft.after)
        done = aft.after.outcome >= 10
        reward = reward - cfg["cleared"] * done.float()
        v = score(target_net, board, ctx)
        q = reward + cfg["gamma"] * (~done).float() * v

        qmax = torch.full((n,), -1e9, device=device).scatter_reduce(0, g, q, "amax")
        if bool(prev_ok.any()):
            k = int(prev_ok.sum())
            idx = (torch.arange(k, device=device) + pos) % size
            buf_board[idx] = prev_board[prev_ok].bool()
            buf_ctx[idx] = prev_ctx[prev_ok].bool()
            buf_y[idx] = qmax[prev_ok]
            full |= pos + k >= size
            pos = (pos + k) % size

        eps = cfg["eps_end"] + (cfg["eps_start"] - cfg["eps_end"]) * max(0.0, 1 - step / cfg["eps_decay_steps"])
        explore = torch.rand(n, generator=gen, device=device) < eps
        noise = torch.rand(len(q), generator=gen, device=device) * 1e6
        pick = choose(aft, torch.where(explore[g], noise, q), n)
        stuck = pick < 0  # no placement at all (never seen; restart those)
        pick = pick.clamp(min=0)
        prev_board, prev_ctx = board[pick], ctx[pick]
        ep_reward += torch.where(stuck, 0.0, reward[pick])
        b = S.where(~stuck, aft.after.take(pick), b)

        restart = stuck | done[pick] | (torch.rand(n, generator=gen, device=device) < cfg["restart_prob"])
        prev_ok = ~restart
        if bool(restart.any()):
            b = S.reset_rows(b, restart, random_seeds(n, gen, device))
            phase = torch.where(restart, torch.randint(0, tgt.len, (n,), generator=gen, device=device), phase)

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
            res = validate(net, cfg, tgt, val_seeds)
            net.train()
            val = res["val_band"]
            entry = {"step": step, **res, "best": round(max(best_val, val), 4)}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            if val > best_val:
                best_val = val
                torch.save({"model": net.state_dict(), "config": cfg, "step": step, "val_band": val},
                           run_dir / "best.pt")
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            torch.save({"model": net.state_dict(), "config": cfg, "step": step}, run_dir / "latest.pt")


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


if __name__ == "__main__":
    main()
