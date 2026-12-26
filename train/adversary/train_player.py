"""Fine-tune a copy of the Player against dealers, mixed with normal 7-bag games (ADR 0013).

The learning rule is that of train/value_rl/train.py (fitted TD on afterstates, reward = lines), and so are
the network's size and inputs. What differs is where the games come from. The games are split into groups,
each with its own dealer: the plain 7-bag with the phone-like noise of ADR 0004, scripted dealers, and any
number of trained Adversaries. The penalty rule applies to all but the 7-bag, and during a penalty the Player
being trained picks the pieces itself.

Checkpoints are chosen on validation seeds: mean pieces survived over the validation dealers, scaled down
when normal play gets worse than the original v1's (10% misplays: lines below `keep_normal` of its
lines on the same seeds; 5% misplays: any lost game).

    python -m train.adversary.train_player --config train/configs/player_scripted.json [--resume]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

from eval.harness import eval_seeds, play as harness_play, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import PenaltyConfig
from train.value_rl.model import ROWS, ValueNet, encode
from train.value_rl.train import Buffer, column_off

from . import game as G, match as M
from .model import load_player

DEFAULTS = dict(
    name="player", init="train/value_rl/checkpoints/v1.pt", normal_from="train/value_rl/checkpoints/v1.pt", gamma=0.99, lr=3e-5, batch=2048,
    updates_per_step=2, buffer=2_000_000, warmup=100_000, target_tau=0.002, eps=0.01, max_pieces=2000,
    penalty={}, steps=1_000_000, max_minutes=None,
    groups=[{"dealer": "bag", "envs": 512, "misplay": [0.0, 0.05, 0.1], "col_off": 0.02, "misread": 0.001}],
    val_dealers=["sz"], val_every=3000, val_games=48, val_cap=600, keep_normal=0.9, normal_cap=2500,
    log_every=250, save_every=2000, seed=0, device="cuda",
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


def normal_play(net, gamma: float, seeds: list[int], cap: int, device) -> tuple[float, int]:
    """Plain 7-bag games: mean lines at 10% misplays, and games lost at 5%. The noise is the same every time."""
    def act(before, s, aft, ids):
        board, ctx = encode(aft.after, net.context)
        q = (aft.after.lines - before.lines[aft.game]).float() + gamma * (~G.topped_out(aft.after)).float() * G.values(net, board, ctx)
        dense = torch.full(s.valid.shape, float("-inf"), device=board.device)
        dense[aft.game, aft.slot] = q
        return dense.argmax(1)

    r10 = harness_play(act, seeds, cap, device, misplay=0.1, noise_seed=1)
    r5 = harness_play(act, seeds, cap, device, misplay=0.05, noise_seed=2)
    return sum(r10["lines"]) / len(seeds), len(seeds) - sum(r5["capped"])


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.backends.cudnn.benchmark = True
    G.EXACT = False
    half = torch.bfloat16 if device.type == "cuda" else None
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    init = torch.load(cfg["init"], map_location=device, weights_only=False)
    arch = {k: init["config"].get(k, d) for k, d in (("channels", 32), ("hidden", 128), ("context", 16))}
    net = ValueNet(**arch).to(device).to(memory_format=torch.channels_last)
    net.load_state_dict(init["model"])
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
    # What the harness and the exporter read from a Player checkpoint, plus this run's settings.
    saved_cfg = {**arch, "gamma": cfg["gamma"], "reward": "lines", "mode": "zen", "adversary_run": cfg}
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

    val_seeds = M.seeds_for("val", cfg["val_games"])
    assert not set(val_seeds) & (set(eval_seeds(1000)) | set(M.seeds_for("eval", 1000)))
    rule = PenaltyConfig(**cfg["penalty"])

    # Groups: consecutive blocks of games, each with a dealer and a noise level.
    dealers, misplay, col_off, misread, group = [], [], [], [], []
    for i, g in enumerate(cfg["groups"]):
        k = g["envs"]
        dealers.append((k, M.make_dealer(g["dealer"], target, device)[1]))
        levels = torch.tensor(g.get("misplay", [0.0]), device=device)
        misplay.append(levels[torch.arange(k, device=device) % len(levels)])
        col_off.append(torch.full((k,), g.get("col_off", 0.0), device=device))
        misread.append(torch.full((k,), g.get("misread", 0.0), device=device))
        group.append(torch.full((k,), i, device=device))
    p_env, col_off, misread, group = map(torch.cat, (misplay, col_off, misread, group))
    n, names = len(group), [g["dealer"].split("=")[0] for g in cfg["groups"]]
    val_dealers = [M.make_dealer(spec, net, device) for spec in cfg["val_dealers"]]

    if "normal_ref" not in state:  # v1, whatever this run starts from
        ref = load_player(cfg["normal_from"], device).to(memory_format=torch.channels_last)
        state["normal_ref"], lost5 = normal_play(ref, cfg["gamma"], val_seeds, cfg["normal_cap"], device)
        emit({"step": state["step"], "normal_ref_lines_at_10": round(state["normal_ref"], 1), "lost_at_5": lost5})
    arena = G.Arena(V.reset(zen_rules(seeds(n).tolist()), device), rule, dealers, device)
    buf = Buffer(cfg["buffer"], device, arch["context"])
    prev_board, prev_ctx = torch.zeros(n, 1, ROWS, V.W, device=device), torch.zeros(n, arch["context"], device=device)
    prev_ok = torch.zeros(n, dtype=torch.bool, device=device)
    fin = torch.zeros(4, len(names), device=device)  # finished, pieces, penalties, cut
    losses: list[torch.Tensor] = []
    t0, minutes0 = time.perf_counter(), state["minutes"]
    tick, tick_step = t0, state["step"]

    def players_pick(b: V.Batch, rows: torch.Tensor) -> torch.Tensor:
        return G.penalty_values(target, cfg["gamma"], b).argmax(1)

    while state["step"] < cfg["steps"]:
        d = arena.deal(players_pick)
        b = arena.b
        s, aft = V.valid_afterstates(b)
        board, ctx = encode(aft.after, arch["context"])
        lost = G.topped_out(aft.after)
        flip = torch.rand(board.shape, generator=gen, device=device) < misread[aft.game].view(-1, 1, 1, 1)
        v = G.values(target, torch.where(flip, 1 - board, board), ctx)
        q = (aft.after.lines - b.lines[aft.game]).float() + cfg["gamma"] * (~lost).float() * v

        # Target of each game's previous afterstate: expectation over this turn's (possibly noisy) move.
        qmax = G.scatter_max(q, aft.game, n)
        qsum = torch.zeros(n, device=device).index_add_(0, aft.game, q)
        cnt = torch.zeros(n, device=device).index_add_(0, aft.game, torch.ones_like(q))
        y = (1 - p_env) * qmax + p_env * qsum / cnt.clamp(min=1)
        if bool(prev_ok.any()):
            buf.add(prev_board[prev_ok], prev_ctx[prev_ok], y[prev_ok])

        dense = torch.full(s.valid.shape, float("-inf"), device=device)
        dense[aft.game, aft.slot] = q
        action = dense.argmax(1)
        rnd = torch.rand(s.valid.shape, generator=gen, device=device).masked_fill(~s.valid, -1).argmax(1)
        u = torch.rand(n, generator=gen, device=device)
        action = torch.where(u < cfg["eps"] + p_env, rnd, action)
        off = torch.rand(n, generator=gen, device=device) < col_off
        action = torch.where(off, column_off(action, s.valid, gen), action)

        k = G.row_of(action, s, aft)
        after, over = aft.after.take(k), lost[k]
        prev_board, prev_ctx = board[k], ctx[k]
        cut = ~over & (after.pieces >= cfg["max_pieces"])
        prev_ok = ~over & ~cut
        fin.index_add_(1, group, torch.stack([over, over * after.pieces, d.started, cut]).float())
        arena.advance(after)
        arena.restart(over | cut, seeds(n))
        state["step"] += 1
        step = state["step"]

        if len(buf) >= cfg["warmup"]:
            for _ in range(cfg["updates_per_step"]):
                xb, xc, yt = buf.sample(cfg["batch"], gen)
                pred = net.head(torch.cat([G.features(net, xb, half), xc], 1)).squeeze(1)
                loss = Fn.smooth_l1_loss(pred, yt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), cfg["target_tau"])
            losses.append(loss.detach())

        state["minutes"] = minutes0 + (time.perf_counter() - t0) / 60
        if step % cfg["log_every"] == 0:
            f = fin.tolist()
            entry = {"step": step, "minutes": round(state["minutes"], 1), "buffer": len(buf), "v_mean": round(float(v.mean()), 2),
                     "loss": round(float(torch.stack(losses).mean()), 4) if losses else None,
                     "steps_per_s": round((step - tick_step) / (time.perf_counter() - tick), 1)}
            for i, name in enumerate(names):
                entry[name] = {"lost": int(f[0][i]), "pieces": round(f[1][i] / max(1, f[0][i]), 1), "cut": int(f[3][i]),
                               "penalties": int(f[2][i])}
            emit(entry)
            fin.zero_()
            losses = []
            tick, tick_step = time.perf_counter(), step
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise SystemExit("the network has non-finite weights: stopping")
        out_of_time = cfg["max_minutes"] is not None and state["minutes"] >= cfg["max_minutes"]
        last = step == cfg["steps"] or out_of_time
        if step % cfg["val_every"] == 0 or last:
            net.eval()
            entry = {"step": step}
            total = 0.0
            for name, dealer in val_dealers:
                r = M.summarize(M.series(net, dealer, val_seeds, cfg["val_cap"], rule, device), cfg["val_cap"])
                entry[f"val_{name}"] = {"mean": r["mean_pieces"], "median": r["median_pieces"], "capped": r["capped"]}
                total += r["mean_pieces"] / len(val_dealers)
            lines, lost5 = normal_play(net, cfg["gamma"], val_seeds, cfg["normal_cap"], device)
            net.train()
            val = total * min(1.0, lines / (cfg["keep_normal"] * state["normal_ref"])) * (1 - lost5 / len(val_seeds)) ** 2
            better = val > state["best"]
            state["best"] = max(state["best"], val)
            emit(entry | {"val_pieces": round(total, 1), "lines_at_10": round(lines, 1), "lost_at_5": lost5,
                          "score": round(val, 1), "best": round(state["best"], 1)})
            if better:
                save(run_dir / "best.pt", val=entry, step=step)
        if step % cfg["save_every"] == 0 or last:
            save(run_dir / "latest.pt", target=target.state_dict(), opt=opt.state_dict(), step=step)
        if out_of_time:
            break
    (run_dir / "done").write_text(json.dumps(state))
    print("done", flush=True)


if __name__ == "__main__":
    main()
