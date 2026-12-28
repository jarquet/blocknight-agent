"""Train a Player on winning the match (see win.py) against frozen Adversaries.

Each game has its own piece cap, drawn from `caps`. The Player wins if it reaches the cap and loses if it tops
out. The network learns the chance of winning from each afterstate, by TD(lambda) over segments of `segment` turns:
the target of an afterstate mixes the best next chance (from a slow copy of the network) with what the
game led to. An exploring move is not followed further, so mistakes made on purpose do not lower the estimate.

`deal_noise` replaces a small share of the dealers' picks by random ones. The Adversaries are deterministic, and
without noise the Player would see the same few games over and over.

It starts from a Player trained on lines: value V becomes the logit (V - init_mid) / init_scale, which ranks
placements almost the same way, and the new inputs start with weight zero.

    python -m train.adversary.train_player_win --config train/configs/player_win.json [--resume]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

from eval.harness import eval_seeds, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import SHAPES, PenaltyConfig
from train.value_rl.model import ROWS, ValueNet, load_widened
from train.value_rl.train import Buffer

from . import game as G, match as M, win as W

DEFAULTS = dict(
    name="player_win", init="train/adversary/checkpoints/player_a3.pt", init_mid=15.0, init_scale=4.0,
    lr=1e-4, batch=2048, updates_per_step=2, buffer=500_000, warmup=60_000, target_tau=0.005,
    lam=0.95, segment=32, eps=0.01, deal_noise=0.02, caps=[100, 400], penalty={}, steps=1_000_000, max_minutes=None,
    groups=[], val_dealers=[], val_cap=220, val_games=100, val_every=2000, log_every=256, blind=False, nohold=False, seed=0, device="cuda",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="KEY=JSON, overrides the config")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    cfg = DEFAULTS | json.loads(Path(args.config).read_text())
    for kv in args.set:
        k, v = kv.split("=", 1)
        assert k in cfg, k
        cfg[k] = json.loads(v)
    run_dir = Path(args.out) / cfg["name"]
    if (run_dir / "latest.pt").exists() and not args.resume:
        raise SystemExit(f"{run_dir} already has a run: pass --resume, or choose another name")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    train(cfg, run_dir)


def start_net(cfg: dict, device) -> tuple[ValueNet, dict]:
    init = torch.load(cfg["init"], map_location=device, weights_only=False)
    arch = {"channels": init["config"].get("channels", 32), "hidden": init["config"].get("hidden", 128), "context": W.CONTEXT}
    net = ValueNet(**arch).to(device)
    load_widened(net, init["model"])
    if init["config"].get("objective") != "win":
        with torch.no_grad():
            net.head[2].weight /= cfg["init_scale"]
            net.head[2].bias.sub_(cfg["init_mid"]).div_(cfg["init_scale"])
    net.wins, net.blind, net.nohold = True, cfg["blind"], cfg["nohold"]
    return net, arch


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.backends.cudnn.benchmark = True
    G.EXACT = False
    half = torch.bfloat16 if device.type == "cuda" else None
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    net, arch = start_net(cfg, device)
    net = net.to(memory_format=torch.channels_last)
    target = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    state = {"step": 0, "best": float("-inf"), "minutes": 0.0}
    if (run_dir / "latest.pt").exists():
        ck = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        target.load_state_dict(ck["target"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        gen.manual_seed(cfg["seed"] + 1000 + state["step"])
        print(f"resumed at {state}", flush=True)
    saved_cfg = {**arch, "objective": "win", "blind": cfg["blind"], "nohold": cfg["nohold"], "mode": "zen", "adversary_run": cfg}
    log = (run_dir / "log.jsonl").open("a")

    def emit(entry: dict) -> None:
        print(json.dumps(entry), flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()

    def save(path: Path, **extra) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": net.state_dict(), "config": saved_cfg, "state": dict(state), **extra}, tmp)
        tmp.replace(path)

    def seeds(k: int) -> torch.Tensor:
        hi = torch.randint(-(2**31), 2**31, (k,), generator=gen, device=device, dtype=torch.int64)
        return (hi << 32) | torch.randint(0, 2**32, (k,), generator=gen, device=device, dtype=torch.int64)

    def new_caps(k: int) -> torch.Tensor:
        return torch.randint(cfg["caps"][0], cfg["caps"][1] + 1, (k,), generator=gen, device=device)

    val_seeds = M.seeds_for("val", cfg["val_games"])
    assert not set(val_seeds) & (set(eval_seeds(1000)) | set(M.seeds_for("eval", 1000)))
    rule = PenaltyConfig(**cfg["penalty"])
    dealers = [(g["envs"], M.make_dealer(g["dealer"], target, device)[1]) for g in cfg["groups"]]
    names = [g["dealer"].split("=")[0] for g in cfg["groups"]]
    group = torch.cat([torch.full((k,), i, device=device) for i, (k, _) in enumerate(dealers)])
    n, rows_n = len(group), torch.arange(len(group), device=device)
    val_dealers = [M.make_dealer(spec, net, device) for spec in cfg["val_dealers"]]

    arena = G.Arena(V.reset(zen_rules(seeds(n).tolist()), device), rule, dealers, device)
    cap = arena.cap = new_caps(n)  # the Adversary may see the pieces left too
    buf = Buffer(cfg["buffer"], device, W.CONTEXT)
    h = cfg["segment"]
    board = torch.zeros(h, n, ROWS, V.W, dtype=torch.bool, device=device)  # the afterstate each turn started from
    ctx = torch.zeros(h, n, W.CONTEXT, device=device)
    best_p, out = torch.zeros(h, n, device=device), torch.zeros(h, n, device=device)
    ok, greedy, done = (torch.zeros(h, n, dtype=torch.bool, device=device) for _ in range(3))
    prev_board, prev_ctx = torch.zeros(n, 1, ROWS, V.W, device=device), torch.zeros(n, W.CONTEXT, device=device)
    prev_ok = torch.zeros(n, dtype=torch.bool, device=device)
    fin = torch.zeros(4, len(names), device=device)  # finished, won, pieces of lost games, penalties
    losses: list[torch.Tensor] = []
    t0, minutes0 = time.perf_counter(), state["minutes"]
    tick, tick_step, lam = t0, state["step"], cfg["lam"]

    def players_pick(b: V.Batch, rows: torch.Tensor) -> torch.Tensor:
        return W.penalty_values(target, b, arena.pen.take(rows), cap[rows]).argmax(1)

    def noise(turn: G.Turn, shape: torch.Tensor) -> torch.Tensor:
        rnd = torch.randint(0, SHAPES, (n,), generator=gen, device=device)
        return torch.where(torch.rand(n, generator=gen, device=device) < cfg["deal_noise"], rnd, shape)

    while state["step"] < cfg["steps"]:
        i = state["step"] % h
        d = arena.deal(players_pick, noise)
        s, aft, logit, bd, cx = W.placements(target, arena.b, arena.pen, cap)
        p = torch.sigmoid(logit)
        best = G.chosen_row(logit, s, aft, n)
        rnd = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid | (s.hold.bool() if cfg["nohold"] else ~s.valid), -1).argmax(1)
        explore = torch.rand(n, generator=gen, device=device) < cfg["eps"]
        k = torch.where(explore, G.row_of(rnd, s, aft), best)
        after = aft.after.take(k)
        lost = G.topped_out(after)
        won = ~lost & (after.pieces >= cap)
        board[i], ctx[i], ok[i] = prev_board.squeeze(1).bool(), prev_ctx, prev_ok
        best_p[i], greedy[i], done[i], out[i] = p[best], k == best, lost | won, won.float()
        over = lost | won
        prev_board, prev_ctx, prev_ok = bd[k], cx[k], ~over
        fin.index_add_(1, group, torch.stack([over, won, lost * after.pieces, d.started]).float())
        arena.advance(after)
        arena.restart(over, seeds(n))
        cap = arena.cap = torch.where(over, new_caps(n), cap)
        state["step"] += 1
        step = state["step"]

        if i == h - 1:
            y = p[k]  # what the last afterstate of the segment is worth
            for j in range(h - 1, -1, -1):
                y = torch.where(greedy[j], (1 - lam) * best_p[j] + lam * torch.where(done[j], out[j], y), best_p[j])
                if bool(ok[j].any()):
                    buf.add(board[j][ok[j]].unsqueeze(1).float(), ctx[j][ok[j]], y[ok[j]])
            if len(buf) >= cfg["warmup"]:
                for _ in range(cfg["updates_per_step"] * h):
                    xb, xc, yt = buf.sample(cfg["batch"], gen)
                    pred = net.head(torch.cat([G.features(net, xb, half), xc], 1)).squeeze(1)
                    loss = Fn.binary_cross_entropy_with_logits(pred, yt)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), cfg["target_tau"])
                losses.append(loss.detach())

        state["minutes"] = minutes0 + (time.perf_counter() - t0) / 60
        if step % cfg["log_every"] == 0:
            f = fin.tolist()
            entry = {"step": step, "minutes": round(state["minutes"], 1), "p_mean": round(float(p[best].mean()), 3),
                     "loss": round(float(torch.stack(losses).mean()), 4) if losses else None,
                     "steps_per_s": round((step - tick_step) / (time.perf_counter() - tick), 1)}
            for g, name in enumerate(names):
                entry[name] = {"games": int(f[0][g]), "won": round(f[1][g] / max(1, f[0][g]), 3),
                               "lost_after": round(f[2][g] / max(1, f[0][g] - f[1][g]), 1), "penalties": int(f[3][g])}
            emit(entry)
            fin.zero_()
            losses = []
            tick, tick_step = time.perf_counter(), step
            if not all(torch.isfinite(q).all() for q in net.parameters()):
                raise SystemExit("the network has non-finite weights: stopping")
        out_of_time = cfg["max_minutes"] is not None and state["minutes"] >= cfg["max_minutes"]
        last = step == cfg["steps"] or out_of_time
        if step % cfg["val_every"] == 0 or last:
            net.eval()
            entry, total = {"step": step}, 0.0
            for name, dealer in val_dealers:
                r = M.summarize(M.series(net, dealer, val_seeds, cfg["val_cap"], rule, device), cfg["val_cap"])
                entry[f"val_{name}"] = {"won": r["capped"] / r["games"], "median": r["median_pieces"], "distinct": r["distinct_games"]}
                total += r["capped"] / r["games"] / len(val_dealers)
            net.train()
            better = total > state["best"]
            state["best"] = max(state["best"], total)
            emit(entry | {"val_won": round(total, 3), "best": round(state["best"], 3)})
            if better:
                save(run_dir / "best.pt", val=entry, step=step)
            save(run_dir / "latest.pt", target=target.state_dict(), opt=opt.state_dict(), step=step)
        if out_of_time:
            break
    (run_dir / "done").write_text(json.dumps(state))
    print("done", flush=True)


if __name__ == "__main__":
    main()
