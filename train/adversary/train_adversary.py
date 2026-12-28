"""Q-learning for the Adversary against one or more frozen Players (ADR 0013).

Each step, every game gets a pick (the Adversary's with epsilon exploration, or the Player's during a
penalty), and the Player places its piece. The reward is 1 when the Player tops out, so with gamma < 1 a
faster win is worth more. There is no cost for penalties. Potential-based shaping on stack height and holes
speeds up learning and leaves the best strategy unchanged.

Transitions go into a time-ordered replay (steps x games), from which n-step double-Q targets are built.
At a penalty state the Adversary does not choose, so the target bootstraps from the value of the pick that
the Player actually made there, not from the maximum.

Exploration: each game has its own epsilon, a few games deal alternating S and Z, and `avoid_games` of the
games apply the scripted filter (no avoidable penalty) to the network's own ranking. Without those games a
policy that starts to break the rule all the time never tops the Player out again, and has nothing to learn
from (runs adversary_c2 and c3). The filter is only a source of experience: the trained policy is unfiltered.

The curriculum is a list of stages, each with its own penalty settings (null = rule off). A new stage starts
fresh games and an empty replay, and keeps the network. After every `val_every` steps the trainer plays
the validation seeds without exploration under the current stage's rule. The best network of each stage is
the one with the fewest pieces survived on average (over the newest `val_players` Players, weighted like their games); best.pt is that
of the last stage reached.

    python -m train.adversary.train_adversary --config train/configs/adversary_c.json [--resume]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn

from eval.harness import eval_seeds, zen_rules
from sim.vectorized import env as V
from sim.vectorized.penalty import OFF, SHAPES, PenaltyConfig
from train.value_rl.model import ROWS

from . import game as G, match as M, win as W
from .model import CHANCE_CONTEXT, CONTEXT, MATCH_CONTEXT, ORDER_CONTEXT, AdversaryNet, encode, load_adversary, load_player

WOULD = slice(CONTEXT + 7, CONTEXT + 14)  # where the inputs say which picks would be penalized (ChanceRules.extra)

DEFAULTS = dict(
    name="adversary", players=["train/value_rl/checkpoints/v1.pt"], envs=1024, gamma=0.985, n_step=3,
    lr=1e-4, batch=2048, updates_per_step=4, replay_steps=1500, warmup_steps=60, target_tau=0.005,
    eps_max=0.3, eps_power=6.0, sz_games=0.1, avoid_games=0.0, val_avoid=False, max_pieces=800, shape_height=0.3, shape_holes=0.3,
    pressure=0.0,  # reward per turn for a high, holey board: something to learn from when no match is ever lost
    channels=32, hidden=256, init=None, conv_from="train/value_rl/checkpoints/v1.pt",
    masked=False,  # chance rule: never take an avoidable penalty, in play, exploration, targets and validation
    caps=None,  # [low, high]: each match has its own piece cap, and reaching it ends the game with no reward
    dial=None,  # t of a "tilt" dial (dial.py): the network sets odds, the picks are drawn from them, and leaning costs t per nat
    nohold=False,  # the Players may not use Hold
    stages=[{"steps": 20000, "penalty": None}], max_minutes=None,
    val_every=2000, val_players=3, val_games=64, val_cap=600, log_every=250, save_every=2000, seed=0, device="cuda",
)


def penalty_of(stage: dict) -> PenaltyConfig:
    return OFF if stage["penalty"] is None else PenaltyConfig(**stage["penalty"])


class Replay:
    """The last T steps of all N games, in time order."""

    def __init__(self, t: int, n: int, device, context: int = CONTEXT):
        self.t, self.n, self.pos, self.filled = t, n, 0, 0
        z = lambda *s, dtype=torch.float32: torch.zeros(t, n, *s, dtype=dtype, device=device)  # noqa: E731
        self.board, self.ctx = z(ROWS, V.W, dtype=torch.bool), z(context)
        self.action = z(dtype=torch.int64)
        self.reward = z()
        self.done, self.cut, self.forced, self.valid = (z(dtype=torch.bool) for _ in range(4))

    def clear(self) -> None:
        self.pos = self.filled = 0

    def add(self, board, ctx, action, reward, done, cut, forced, valid) -> None:
        i = self.pos
        self.board[i], self.ctx[i], self.action[i], self.reward[i] = board.squeeze(1).bool(), ctx, action, reward
        self.done[i], self.cut[i], self.forced[i], self.valid[i] = done, cut, forced, valid
        self.pos = (i + 1) % self.t
        self.filled = min(self.filled + 1, self.t)

    def sample(self, k: int, n_step: int, gamma: float, gen):
        """States with their n-step reward, and the state n steps later to bootstrap from."""
        dev = self.reward.device
        start = self.pos if self.filled == self.t else 0
        off = torch.randint(0, self.filled - n_step, (k,), device=dev, generator=gen)
        e = torch.randint(0, self.n, (k,), device=dev, generator=gen)
        at = lambda i: (start + off + i) % self.t  # noqa: E731
        t0 = at(0)
        ret, alive, ok = torch.zeros(k, device=dev), torch.ones(k, device=dev), self.valid[t0, e]
        for i in range(n_step):
            t = at(i)
            ret += gamma**i * alive * self.reward[t, e]
            alive = alive * (~self.done[t, e]).float()
            ok = ok & ~(self.cut[t, e] & (alive > 0))  # the game was stopped at the length limit
        tn = at(n_step)
        obs = lambda t: (self.board[t, e].unsqueeze(1).float(), self.ctx[t, e])  # noqa: E731
        return obs(t0), self.action[t0, e], ret, alive * gamma**n_step, ok.float(), obs(tn), self.action[tn, e], self.forced[tn, e]


def potential(b: V.Batch, cfg: dict) -> torch.Tensor:
    occ = b.board[:, :ROWS] != 0
    rows = torch.arange(1, ROWS + 1, device=occ.device).view(1, -1, 1)
    top = (occ * rows).flatten(1).amax(1).float()
    covered = occ.flip(1).cummax(1).values.flip(1)
    holes = (covered & ~occ).sum((1, 2)).float()
    return cfg["shape_height"] * (top / 20).clamp(max=1) + cfg["shape_holes"] * (holes / 20).clamp(max=1)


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


def slices(n: int, weights: list[int]) -> list[tuple[int, int]]:
    """Consecutive blocks of n games, sized by weight."""
    edges = [n * sum(weights[:i]) // sum(weights) for i in range(len(weights) + 1)]
    return list(zip(edges, edges[1:]))


def weighted(paths: list[str]) -> tuple[list[str], list[int]]:
    """Distinct paths, and how often each is listed: a Player listed twice gets twice the games."""
    distinct = list(dict.fromkeys(paths))
    return distinct, [paths.count(p) for p in distinct]


def pooled_values(nets, blocks):
    """V for afterstate rows of games split into consecutive blocks, one network per block."""
    if len(nets) == 1:
        return lambda board, ctx, game: G.values(nets[0], board, ctx)

    def fn(board, ctx, game):
        edges = torch.searchsorted(game, torch.tensor([lo for lo, _ in blocks] + [blocks[-1][1]], device=game.device)).tolist()
        return torch.cat([G.values(net, board[lo:hi], ctx[lo:hi]) if hi > lo else board.new_zeros(0)
                          for net, lo, hi in zip(nets, edges, edges[1:])])
    return fn


def best_moves(nets, blocks, b: V.Batch, pen, cap) -> V.Batch:
    """The boards after each Player's best placement, where some Players may play to win (win.py)."""
    parts = []
    for net, (lo, hi) in zip(nets, blocks):
        c = b.map(lambda t: t[lo:hi])
        if W.wins(net):
            s, aft, q, _, _ = W.placements(net, c, pen.take(slice(lo, hi)), cap[lo:hi])
        else:
            s, aft, q = G.placement_values(lambda bd, cx, g: G.values(net, bd, cx), M.GAMMA, c)
        parts.append(aft.after.take(G.chosen_row(q, s, aft, hi - lo)))
    return V.replace(parts[0], **{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(parts[0])
                                  if isinstance(getattr(parts[0], f.name), torch.Tensor)})


def train(cfg: dict, run_dir: Path) -> None:
    device = torch.device(cfg["device"])
    torch.backends.cudnn.benchmark = True
    G.EXACT = False
    half = torch.bfloat16 if device.type == "cuda" else None
    forward = lambda m, board, ctx: m.head(torch.cat([G.features(m, board, half), ctx], 1))  # noqa: E731
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    n = cfg["envs"]
    paths, weights = weighted(cfg["players"])
    players = [load_player(p, device).to(memory_format=torch.channels_last) for p in paths]
    for p in players:
        p.nohold = cfg["nohold"] or p.nohold
    blocks = slices(n, weights)
    player_of = torch.cat([torch.full((hi - lo,), i, device=device) for i, (lo, hi) in enumerate(blocks)])
    value_fn = pooled_values(players, blocks)

    chance = any((s["penalty"] or {}).get("p_limit") for s in cfg["stages"])
    assert chance or not (cfg["caps"] or cfg["masked"])
    order = any((s["penalty"] or {}).get("order") for s in cfg["stages"])
    assert cfg["caps"] or not order
    context = ORDER_CONTEXT if order else MATCH_CONTEXT if cfg["caps"] else CHANCE_CONTEXT if chance else CONTEXT
    assert cfg["caps"] or not any(map(W.wins, players))
    net = AdversaryNet(cfg["channels"], cfg["hidden"], context).to(device).to(memory_format=torch.channels_last)
    if cfg["init"]:
        net.load_state_dict(load_adversary(cfg["init"], device, context).state_dict())
    elif cfg["conv_from"]:
        net.conv.load_state_dict(load_player(cfg["conv_from"], device).conv.state_dict())
    target = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    state = {"step": 0, "stage": 0, "stage_step": 0, "best": float("inf"), "minutes": 0.0}
    if (run_dir / "latest.pt").exists():
        ck = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        target.load_state_dict(ck["target"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        gen.manual_seed(cfg["seed"] + 1000 + state["step"])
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
        torch.save({"model": net.state_dict(), "config": cfg, "state": dict(state), **extra}, tmp)
        tmp.replace(path)

    # Exploration: each game keeps its own epsilon, from eps_max down to nearly 0. Some games deal S and Z.
    frac = torch.rand(n, generator=gen, device=device)
    eps = cfg["eps_max"] ** (1 + cfg["eps_power"] * frac)
    replay = Replay(cfg["replay_steps"], n, device, context)
    t0, minutes0 = time.perf_counter(), state["minutes"]
    out_of_time = False

    while state["stage"] < len(cfg["stages"]) and not out_of_time:
        stage = cfg["stages"][state["stage"]]
        rule = penalty_of(stage)
        b = V.reset(zen_rules(seeds(n).tolist()), device)
        arena = G.Arena(b, rule, [(n, G.Net(net))], device)
        new_caps = lambda: torch.randint(cfg["caps"][0], cfg["caps"][1] + 1, (n,), generator=gen, device=device)  # noqa: E731
        arena.cap = new_caps() if cfg["caps"] else None
        replay.clear()
        sz = torch.rand(n, generator=gen, device=device) < cfg["sz_games"]
        careful = torch.rand(n, generator=gen, device=device) < cfg["avoid_games"]
        phi = torch.zeros(n, device=device)
        # Finished games since the last log: count, pieces; plus penalties and picks.
        fin = torch.zeros(6, device=device)
        losses: list[torch.Tensor] = []
        tick, tick_step = time.perf_counter(), state["step"]

        def explore(turn: G.Turn, shape: torch.Tensor) -> torch.Tensor:
            if cfg["dial"]:
                p = torch.softmax(arena.dealers[0][1].q(turn).double() / cfg["dial"], 1)
                shape = torch.multinomial(p, 1, generator=gen).squeeze(1)
                rnd = torch.randint(0, SHAPES, (n,), generator=gen, device=device)
                return torch.where(torch.rand(n, generator=gen, device=device) < eps, rnd, shape)
            if cfg["masked"]:
                shape = G.avoiding(arena.dealers[0][1].q(turn), turn.would)
                rnd = torch.rand(turn.would.shape, generator=gen, device=device).masked_fill(turn.would & (~turn.would).any(1, keepdim=True), -1).argmax(1)
                return torch.where(torch.rand(n, generator=gen, device=device) < eps, rnd, shape)
            if cfg["avoid_games"]:
                shape = torch.where(careful, G.avoiding(arena.dealers[0][1].q(turn), turn.would), shape)
            shape = torch.where(sz, 3 + turn.b.next_index % 2, shape)
            rnd = torch.randint(0, SHAPES, (n,), generator=gen, device=device)
            return torch.where(torch.rand(n, generator=gen, device=device) < eps, rnd, shape)

        def players_pick(bb: V.Batch, rows: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(len(rows), dtype=torch.int64, device=device)
            who = player_of[rows]
            for i, p in enumerate(players):
                mine = (who == i).nonzero().flatten()
                if len(mine):
                    games = rows[mine]
                    out[mine] = (W.penalty_values(p, bb.take(mine), arena.pen.take(games), arena.cap[games]) if W.wins(p)
                                 else G.penalty_values(p, M.GAMMA, bb.take(mine))).argmax(1)
            return out

        while state["stage_step"] < stage["steps"]:
            obs = encode(arena.b, arena.pen, context, arena.cap)
            d = arena.deal(players_pick, explore)
            b = arena.b
            with torch.no_grad():
                if cfg["caps"]:
                    after = best_moves(players, blocks, b, arena.pen, arena.cap)
                else:
                    s, aft, q = G.placement_values(value_fn, M.GAMMA, b)
                    after = aft.after.take(G.chosen_row(q, s, aft, n))
            lost = G.topped_out(after)
            survived = ~lost & (after.pieces >= arena.cap) if cfg["caps"] else torch.zeros_like(lost)
            done = lost | survived
            cut = ~done & (after.pieces >= cfg["max_pieces"])
            new_phi = potential(after, cfg) * (~done).float()
            # a win must be worth more than the most pressure a match can go on giving
            reward = lost.float() * (1 + cfg["pressure"] / (1 - cfg["gamma"])) + cfg["gamma"] * new_phi - phi + cfg["pressure"] * new_phi
            replay.add(*obs, d.shape, reward, done, cut, d.by_player, ~d.first)
            fin += torch.stack([lost.sum(), (lost * after.pieces).sum(), (cut | survived).sum(), d.started.sum(),
                                d.by_player.sum(), (d.started & d.free).sum()]).float()
            over = done | cut
            arena.advance(after)
            arena.restart(over, seeds(n))
            if cfg["caps"]:
                arena.cap = torch.where(over, new_caps(), arena.cap)
            phi = new_phi * (~over).float()
            sz = torch.where(over, torch.rand(n, generator=gen, device=device) < cfg["sz_games"], sz)
            careful = torch.where(over, torch.rand(n, generator=gen, device=device) < cfg["avoid_games"], careful)
            state["step"] += 1
            state["stage_step"] += 1
            step = state["step"]

            if replay.filled >= cfg["warmup_steps"]:
                for _ in range(cfg["updates_per_step"]):
                    (xb, xc), a, ret, disc, ok, (nb, nc), na, forced = replay.sample(cfg["batch"], cfg["n_step"], cfg["gamma"], gen)
                    if cfg["dial"]:  # the best odds' value: the gain minus t times their distance from uniform
                        with torch.no_grad():
                            y = ret + disc * cfg["dial"] * (torch.logsumexp(forward(target, nb, nc) / cfg["dial"], 1) - math.log(SHAPES))
                    else:
                        with torch.no_grad():
                            qn = forward(net, nb, nc)
                            greedy = G.avoiding(qn, nc[:, WOULD] > 0.5) if cfg["masked"] else qn.argmax(1)
                            a2 = torch.where(forced, na, greedy)
                            y = ret + disc * forward(target, nb, nc).gather(1, a2.unsqueeze(1)).squeeze(1)
                    pred = forward(net, xb, xc).gather(1, a.unsqueeze(1)).squeeze(1)
                    loss = (Fn.smooth_l1_loss(pred, y, reduction="none", beta=0.1) * ok).sum() / ok.sum().clamp(min=1)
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
                picks = n * cfg["log_every"]
                emit({"step": step, "stage": state["stage"], "minutes": round(state["minutes"], 1),
                      "loss": round(float(torch.stack(losses).mean()), 5) if losses else None,
                      "topped_out": int(f[0]), "pieces": round(f[1] / max(1, f[0]), 1), "cut": int(f[2]), "danger": round(float(phi.mean()), 4),
                      "penalties_per_100": round(100 * f[3] / picks, 2), "player_share": round(f[4] / picks, 3),
                      "avoidable_share": round(f[5] / max(1, f[3]), 2),
                      "steps_per_s": round((step - tick_step) / (time.perf_counter() - tick), 1)})
                fin.zero_()
                losses = []
                tick, tick_step = time.perf_counter(), step
                if emit and not all(torch.isfinite(p).all() for p in net.parameters()):
                    raise SystemExit("the network has non-finite weights: stopping")
            last = state["stage_step"] == stage["steps"]
            out_of_time = cfg["max_minutes"] is not None and state["minutes"] >= cfg["max_minutes"]
            if step % cfg["val_every"] == 0 or last or out_of_time:
                net.eval()
                if cfg["dial"]:
                    from . import dial as D
                    score = lambda b, pen, cap: G.values(net, *encode(b, pen, net.context, cap))  # noqa: E731
                    emit({"step": step, "val": D.play(players[-1], score, [("tilt", cfg["dial"] * f) for f in (0.7, 1.0, 1.4)], cfg["val_games"], cfg["val_cap"], device)})
                    save(run_dir / f"step{step}.pt")
                    net.train()
                    if last or out_of_time or step % cfg["save_every"] == 0:
                        save(run_dir / "latest.pt", target=target.state_dict(), opt=opt.state_dict())
                    if out_of_time:
                        break
                    continue
                rows = [M.summarize(M.series(p, G.Net(net, avoid=cfg["masked"]), val_seeds, cfg["val_cap"], rule, device), cfg["val_cap"])
                        for p in players[-cfg["val_players"]:]]
                avoid = rows if cfg["masked"] else [M.summarize(M.series(p, G.Net(net, avoid=True), val_seeds, cfg["val_cap"], rule, device), cfg["val_cap"])
                         for p in players[-(cfg["val_players"] if cfg["val_avoid"] else 1):]]
                net.train()
                w = weights[-cfg["val_players"]:]
                # `val_avoid` chooses checkpoints by the filtered games instead.
                mean = sum(k * r["mean_pieces"] for k, r in zip(w, avoid if cfg["val_avoid"] else rows)) / sum(w)
                if cfg["caps"]:  # the Player's share of wins, as a percentage; the pieces only break ties
                    mean = 100 * sum(k * r["capped"] / r["games"] for k, r in zip(w, avoid if cfg["val_avoid"] else rows)) / sum(w) + mean / 1000
                better = mean < state["best"]
                state["best"] = min(state["best"], mean)
                emit({"step": step, "stage": state["stage"], "val_mean_pieces": round(mean, 1), "best": round(state["best"], 1),
                      "median": [r["median_pieces"] for r in rows], "capped": [r["capped"] for r in rows],
                      "penalties_per_100": [r["penalties_per_100"] for r in rows],
                      "avoidable": [r["avoidable_penalties"] for r in rows],
                      "player_share": [r["player_pick_share"] for r in rows],
                      "with_avoid_filter": avoid[-1]["mean_pieces"]})  # better than unfiltered = its penalties are mistakes
                if better:
                    save(run_dir / f"best_stage{state['stage']}.pt", val=rows)
                    save(run_dir / "best.pt", val=rows)
            if step % cfg["save_every"] == 0 or last or out_of_time:
                save(run_dir / "latest.pt", target=target.state_dict(), opt=opt.state_dict())
            if out_of_time:
                break
        else:
            state["stage"] += 1
            state["stage_step"], state["best"] = 0, float("inf")
            save(run_dir / "latest.pt", target=target.state_dict(), opt=opt.state_dict())
    (run_dir / "done").write_text(json.dumps(state))
    print("done", flush=True)


if __name__ == "__main__":
    main()
