"""Policy-gradient (PPO) training of the Adversary against one or more frozen Players (ADR 0013).

Same games, reward and network as train_adversary.py: 1 for a top-out, discounted, and no cost for penalties.
The seven outputs are action preferences instead of values, and play is still their argmax. Q-learning
worked with the penalty rule off, but not with the strict rule: a top-out is then hundreds of picks away, and
the values of two picks differ by less than the network's error. PPO compares whole stretches of play
(GAE) instead, and keeps the policy from changing too much per update.

During a penalty the Adversary does not choose, so those turns are left out of the policy loss. The value
network (training only) still learns from them, and the returns run straight through them.

`init` may be a Q-network from train_adversary.py: its values are divided by a temperature that gives the
starting policy an entropy of `init_entropy`. A checkpoint of this trainer is loaded as it is.

    python -m train.adversary.train_adversary_ppo --config train/configs/adversary_ppo.json [--resume]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from eval.harness import eval_seeds, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import PenaltyConfig
from train.value_rl.model import ROWS

from . import game as G, match as M
from .model import CONTEXT, AdversaryNet, encode, load_adversary, load_player
from .train_adversary import pooled_values, slices

DEFAULTS = dict(
    name="adversary_ppo", algorithm="ppo", players=["train/value_rl/checkpoints/v1.pt"], init=None, init_entropy=0.5,
    penalty={"threshold_sd": 3.0, "penalty_picks": 3}, envs=1024, horizon=64, gamma=0.99, lam=0.97,
    lr=1e-4, critic_lr=3e-4, epochs=3, minibatch=4096, clip=0.15, entropy=0.003, target_kl=0.03,
    settle_steps=512, critic_only=6, max_pieces=1000, channels=32, hidden=256,
    iterations=400, max_minutes=None, val_every=15, val_games=64, val_cap=600, seed=0, device="cuda",
)


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.backends.cudnn.benchmark = True
    G.EXACT = False
    half = torch.bfloat16 if device.type == "cuda" else None
    forward = lambda m, board, ctx: m.head(torch.cat([G.features(m, board, half), ctx], 1))  # noqa: E731
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n, T, gamma = cfg["envs"], cfg["horizon"], cfg["gamma"]
    players = [load_player(p, device).to(memory_format=torch.channels_last) for p in cfg["players"]]
    blocks = slices(n, len(players))
    player_of = torch.cat([torch.full((hi - lo,), i, device=device) for i, (lo, hi) in enumerate(blocks)])
    value_fn = pooled_values(players, blocks)
    rule = PenaltyConfig(**cfg["penalty"])

    net = AdversaryNet(cfg["channels"], cfg["hidden"]).to(device).to(memory_format=torch.channels_last)
    critic = AdversaryNet(cfg["channels"], cfg["hidden"]).to(device).to(memory_format=torch.channels_last)
    critic.head[2] = torch.nn.Linear(cfg["hidden"], 1).to(device)
    critic.conv.load_state_dict(load_player("train/value_rl/checkpoints/v1.pt", device).conv.state_dict())
    from_q = False
    if cfg["init"]:
        ck = torch.load(cfg["init"], map_location=device, weights_only=False)
        net.load_state_dict(load_adversary(cfg["init"], device).state_dict())
        from_q = ck["config"].get("algorithm") != "ppo"
        if "critic" in ck:
            critic.load_state_dict(ck["critic"])
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": cfg["lr"]},
                            {"params": critic.parameters(), "lr": cfg["critic_lr"]}], eps=1e-5)
    state = {"iteration": 0, "best": float("inf"), "minutes": 0.0}
    if (run_dir / "latest.pt").exists():
        ck = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        state, from_q = ck["state"], False
        gen.manual_seed(cfg["seed"] + 1000 + state["iteration"])
        print(f"resumed at {state}", flush=True)
    log = (run_dir / "log.jsonl").open("a")

    def emit(entry: dict) -> None:
        print(json.dumps(entry), flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()

    def seeds(k: int) -> torch.Tensor:
        hi = torch.randint(-(2**31), 2**31, (k,), generator=gen, device=device, dtype=torch.int64)
        return (hi << 32) | torch.randint(0, 2**32, (k,), generator=gen, device=device, dtype=torch.int64)

    val_seeds = M.seeds_for("val", cfg["val_games"])
    assert not set(val_seeds) & (set(eval_seeds(1000)) | set(M.seeds_for("eval", 1000)))

    def save(path: Path, **extra) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": net.state_dict(), "critic": critic.state_dict(), "config": cfg, "state": dict(state), **extra}, tmp)
        tmp.replace(path)

    def validate() -> None:
        distinct = list(dict.fromkeys(cfg["players"]))
        rows = [M.summarize(M.play(players[cfg["players"].index(p)], G.Net(net), val_seeds, cfg["val_cap"], rule, device),
                            cfg["val_cap"]) for p in distinct]
        avoid = M.summarize(M.play(players[-1], G.Net(net, avoid=True), val_seeds, cfg["val_cap"], rule, device), cfg["val_cap"])
        weights = [cfg["players"].count(p) for p in distinct]
        mean = sum(w * r["mean_pieces"] for w, r in zip(weights, rows)) / sum(weights)
        better = mean < state["best"]
        state["best"] = min(state["best"], mean)
        emit({"iteration": state["iteration"], "minutes": round(state["minutes"], 1), "val_mean_pieces": round(mean, 1),
              "best": round(state["best"], 1), "median": [r["median_pieces"] for r in rows], "capped": [r["capped"] for r in rows],
              "penalties_per_100": [r["penalties_per_100"] for r in rows], "avoidable": [r["avoidable_penalties"] for r in rows],
              "player_share": [r["player_pick_share"] for r in rows],
              "with_avoid_filter": avoid["mean_pieces"]})  # for the newest Player
        if better:
            save(run_dir / "best.pt", val=rows)

    def players_pick(bb: V.Batch, rows: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(rows), dtype=torch.int64, device=device)
        who = player_of[rows]
        for i, p in enumerate(players):
            mine = (who == i).nonzero().flatten()
            if len(mine):
                out[mine] = G.penalty_values(p, M.GAMMA, bb.take(mine)).argmax(1)
        return out

    class Sampler:
        """The current policy, sampled. Keeps the log-probabilities of its picks."""
        ruled = True

        def __call__(self, turn: G.Turn) -> torch.Tensor:
            logits = G.values(net, *encode(turn.b, turn.pen))
            self.logp = torch.log_softmax(logits, 1)
            return torch.multinomial(self.logp.exp(), 1, generator=gen).squeeze(1)

    dealer = Sampler()
    arena = G.Arena(V.reset(zen_rules(seeds(n).tolist()), device), rule, [(n, dealer)], device)
    fin = torch.zeros(6, device=device)

    @torch.no_grad()
    def turn():
        """One turn of all games: observation, pick, its log-probability, and what came of it."""
        obs = encode(arena.b, arena.pen)
        d = arena.deal(players_pick)
        s, aft, q = G.placement_values(value_fn, M.GAMMA, arena.b)
        after = aft.after.take(G.chosen_row(q, s, aft, n))
        done = G.topped_out(after)
        cut = ~done & (after.pieces >= cfg["max_pieces"])
        arena.advance(after)
        rest = torch.zeros(n, device=device)
        if bool(cut.any()):  # stopped at the length limit: the value of going on stands in for the rest
            rest = G.values(critic, *encode(arena.b, arena.pen)) * cut
        fin.add_(torch.stack([done.sum(), (done * after.pieces).sum(), cut.sum(), d.started.sum(), d.by_player.sum(),
                              (d.started & d.free).sum()]).float())
        arena.restart(done | cut, seeds(n))
        logp = dealer.logp.gather(1, d.shape.unsqueeze(1)).squeeze(1)
        return obs, d.shape, logp, done.float() + gamma * rest, done | cut, ~d.first & ~d.by_player

    if from_q:  # Q-values -> preferences: find the temperature that gives the wanted entropy
        for _ in range(60):
            turn()
        q = G.values(net, *encode(arena.b, arena.pen))
        lo, hi = 1e-5, 1.0
        for _ in range(40):
            mid = (lo * hi) ** 0.5
            lp = torch.log_softmax(q / mid, 1)
            lo, hi = (mid, hi) if float(-(lp.exp() * lp).sum(1).mean()) < cfg["init_entropy"] else (lo, mid)
        with torch.no_grad():
            net.head[2].weight /= mid
            net.head[2].bias /= mid
        print(f"starting temperature {mid:.2e}", flush=True)
    for _ in range(cfg["settle_steps"]):  # spread the games over all lengths before learning
        turn()
    fin.zero_()

    z = lambda *s, dtype=torch.float32: torch.zeros(T, n, *s, dtype=dtype, device=device)  # noqa: E731
    board, ctx, act, logp0, rew, end, mine = (z(ROWS, V.W, dtype=torch.bool), z(CONTEXT), z(dtype=torch.int64), z(), z(),
                                              z(dtype=torch.bool), z(dtype=torch.bool))
    t0, minutes0 = time.perf_counter(), state["minutes"]
    if state["iteration"] == 0:
        validate()
    while state["iteration"] < cfg["iterations"]:
        for t in range(T):
            (bd, cx), a, lp, r, e, m = turn()
            board[t], ctx[t], act[t], logp0[t], rew[t], end[t], mine[t] = bd.squeeze(1).bool(), cx, a, lp, r, e, m
        with torch.no_grad():
            last = G.values(critic, *encode(arena.b, arena.pen))
            v = G.values(critic, board.flatten(0, 1).unsqueeze(1).float(), ctx.flatten(0, 1)).view(T, n)
            adv, run = torch.zeros_like(v), torch.zeros(n, device=device)
            for t in reversed(range(T)):
                go = (~end[t]).float()
                nxt = v[t + 1] if t + 1 < T else last
                run = rew[t] + gamma * go * nxt - v[t] + gamma * cfg["lam"] * go * run
                adv[t] = run
            ret = adv + v
            scale = adv[mine].std()
            norm = (adv - adv[mine].mean()) / (scale + 1e-8)
            explained = 1 - (ret - v).var() / (ret.var() + 1e-8)
        flat = lambda x: x.flatten(0, 1)  # noqa: E731
        fb, fc, fa, fl, fn, fr, fm = map(flat, (board, ctx, act, logp0, norm, ret, mine))
        frozen = state["iteration"] < cfg["critic_only"] and not (cfg["init"] and not from_q)
        kls, ents, stop = [], [], False
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(T * n, device=device, generator=gen).split(cfg["minibatch"]):
                xb, xc = fb[idx].unsqueeze(1).float(), fc[idx]
                loss = 5.0 * (forward(critic, xb, xc).squeeze(1) - fr[idx]).square().mean()
                if not frozen and not stop:
                    lp = torch.log_softmax(forward(net, xb, xc), 1)
                    w = fm[idx].float()
                    w = w / w.sum().clamp(min=1)
                    diff = lp.gather(1, fa[idx].unsqueeze(1)).squeeze(1) - fl[idx]
                    ratio = diff.exp()
                    gain = torch.minimum(ratio * fn[idx], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * fn[idx])
                    ent = (-(lp.exp() * lp).sum(1) * w).sum()
                    loss = loss - (gain * w).sum() - cfg["entropy"] * ent
                    kls.append(((ratio - 1 - diff) * w).sum().detach())
                    ents.append(ent.detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
            stop = bool(kls) and float(torch.stack(kls[-8:]).mean()) > cfg["target_kl"]
        state["iteration"] += 1
        state["minutes"] = minutes0 + (time.perf_counter() - t0) / 60
        i = state["iteration"]
        if i % 5 == 0:
            f = fin.tolist()
            fin.zero_()
            emit({"iteration": i, "minutes": round(state["minutes"], 1), "topped_out": int(f[0]),
                  "pieces": round(f[1] / max(1, f[0]), 1), "cut": int(f[2]), "penalties_per_100": round(100 * f[3] / (5 * T * n), 2),
                  "player_share": round(f[4] / (5 * T * n), 3), "avoidable_share": round(f[5] / max(1, f[3]), 2),
                  "entropy": round(float(torch.stack(ents).mean()), 3) if ents else None,
                  "kl": round(float(torch.stack(kls).mean()), 4) if kls else None, "critic_explains": round(float(explained), 3)})
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise SystemExit("the network has non-finite weights: stopping")
        out_of_time = cfg["max_minutes"] is not None and state["minutes"] >= cfg["max_minutes"]
        last_one = out_of_time or i == cfg["iterations"]
        if i % cfg["val_every"] == 0 or last_one:
            validate()
            save(run_dir / "latest.pt", opt=opt.state_dict())
        if last_one:
            break
    (run_dir / "done").write_text(json.dumps(state))
    print("done", flush=True)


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


if __name__ == "__main__":
    main()
