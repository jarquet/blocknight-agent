"""How much the phone's quick search gives up: long simulated Marathon games that use only it.

The quick search (android/core Policy.chooseQuick, ADR 0009) ranks every placement with the CEM baseline's
hand-made features, keeps the best K, and lets the value model pick among those. This plays the same seeds
with the full search (K = all) and with K = 6, 12, 16, and also reports, on the positions the full search
reaches, how often each K picks the full search's move and how often that move was in its shortlist.

    python -m eval.quick_search --checkpoint runs/marathon_points/best.pt --games 64 --cap 100000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from eval.harness import eval_seeds, marathon_rules, play, step_reward, summarize
from sim.vectorized import env as V
from train.baseline_cem.features import afterstate_features
from train.value_rl.model import ValueNet, encode

WEIGHTS = torch.tensor(json.loads(Path("train/baseline_cem/weights.json").read_text())["weights"])
GAMMA = 0.99


def load(checkpoint: str, device: torch.device) -> ValueNet:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    net = ValueNet(cfg["channels"], cfg["hidden"], cfg.get("context", 16)).to(device)
    net.load_state_dict(ckpt["model"])
    return net.eval()


@torch.no_grad()
def q_and_heuristic(net, before: V.Batch, s: V.Slots, aft: V.Afterstates):
    """Dense (games, slots) tensors: the value search's q, and the heuristic score (-inf where invalid)."""
    board, ctx = encode(aft.after, net.context)
    v = net(board, ctx).float()  # fp32, as on the phone
    done = (aft.after.zen_clears > before.zen_clears[aft.game]) | (aft.after.outcome >= 10)
    q = step_reward(before, aft, "points") + GAMMA * (~done).float() * v
    h = (afterstate_features(before, aft) * WEIGHTS.to(q.device)).sum(-1)
    dq = torch.full(s.valid.shape, float("-inf"), device=q.device)
    dh = dq.clone()
    dq[aft.game, aft.slot] = q
    dh[aft.game, aft.slot] = h
    return dq, dh


def shortlist_pick(dq: torch.Tensor, dh: torch.Tensor, k: int | None) -> torch.Tensor:
    if k is None:
        return dq.argmax(1)
    kk = min(k, dh.shape[1])
    top = dh.topk(kk, dim=1).indices
    keep = torch.zeros_like(dq, dtype=torch.bool).scatter_(1, top, True) & torch.isfinite(dh)
    return dq.masked_fill(~keep, float("-inf")).argmax(1)


def policy(net, k: int | None, agreement: dict | None = None, ks=()):
    def act(before, s, aft, ids):
        dq, dh = q_and_heuristic(net, before, s, aft)
        full = dq.argmax(1)
        if agreement is not None:
            for kk in ks:
                pick = shortlist_pick(dq, dh, kk)
                a = agreement.setdefault(kk, [0, 0, 0])
                a[0] += int((pick == full).sum())
                # was the full search's move in the shortlist at all?
                top = dh.topk(min(kk, dh.shape[1]), dim=1).indices
                a[1] += int((top == full.unsqueeze(1)).any(1).sum())
                a[2] += full.numel()
        return shortlist_pick(dq, dh, k)
    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/marathon_points/best.pt")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--cap", type=int, default=100_000)
    ap.add_argument("--ks", default="full,6,12,16")
    ap.add_argument("--misplay", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    args = ap.parse_args()
    device = torch.device(args.device)
    net = load(args.checkpoint, device)
    seeds = eval_seeds(args.games)
    out = {"checkpoint": args.checkpoint, "cap": args.cap, "misplay": args.misplay, "runs": {}}
    for name in args.ks.split(","):
        k = None if name == "full" else int(name)
        agreement: dict = {}
        t0 = time.perf_counter()
        pol = policy(net, k, agreement if k is None else None, ks=(6, 12, 16))
        r = play(pol, seeds, args.cap, device, misplay=args.misplay, rules=marathon_rules)
        entry = summarize(r, args.cap) | {"mean_score": round(sum(r["score"]) / len(r["score"])),
                                          "seconds": round(time.perf_counter() - t0)}
        if agreement:
            entry["agreement_on_full_positions"] = {
                kk: {"same_move": round(a[0] / a[2], 4), "full_move_in_shortlist": round(a[1] / a[2], 4), "positions": a[2]}
                for kk, a in agreement.items()}
        entry["per_game_lines"] = r["lines"]
        out["runs"][name] = entry
        print(name, json.dumps({x: y for x, y in entry.items() if x != "per_game_lines"}), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
