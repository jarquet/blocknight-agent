"""Export Player vs Adversary for the phone (ADR 0013): the two networks, the chance rule's tables, and vectors.

    python -m export.export_match --player train/adversary/checkpoints/player_w5.pt \
        --adversary train/adversary/checkpoints/adversary_e7s1.pt --fork game-mod/block-night

Writes, for the agent app (export/, shipped as assets):
  match_player.onnx/.json      the Player that plays to reach the piece cap (context 26, output = logit of winning)
  match_adversary.onnx/.json   the Adversary (7 values, one per shape), "role": "adversary"
  match_chance.bin             log10 of P(feature >= v) for a random dealer: the Adversary's chance inputs
for the game (the fork):
  core/src/main/resources/match_limits.txt      per threshold: the smallest value of each feature that is too unlikely
  core/src/test/resources/match_rule.json       the rule's vectors
and testdata/vectors/match_rule.json, match_turns.json (whole turns of simulated matches, for the app).

The simulator (sim/vectorized/chance.py, train/adversary) is the source of truth; both ports are checked against it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from eval.harness import zen_rules
from sim.vectorized import env as V
from sim.vectorized.chance import FEATURES, ChanceRules, cached
from sim.vectorized.penalty import SHAPES, PenaltyConfig
from sim.vectorized.tables import on  # noqa: F401  (loads the piece tables)
from train.adversary import game as G, win as W
from train.adversary.model import load_adversary, load_player

WINDOW = 280
PICKS = 3
LIMITS = (0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.02, 0.05)  # thresholds the game can use
NEVER = 99999
VECTORS = Path("testdata/vectors")


def limit_values(p: float) -> torch.Tensor:
    """(WINDOW + 1, 7): the smallest value of each feature at which its own p-value is under the critical level."""
    t = cached(WINDOW, "cpu")
    crit = ChanceRules(1, t, p, PICKS).critical
    far = t.tail <= crit.view(-1, 1, 1)  # the tails never rise with v, so each row is False... True...
    assert bool((far[:, :, 1:] >= far[:, :, :-1]).all())
    first = torch.where(far.any(2), far.to(torch.int8).argmax(2), NEVER)
    return first


def write_limits(path: Path) -> None:
    lines = ["# threshold n " + " ".join(FEATURES) + "   (export/export_match.py in blocknight-agent)"]
    for p in LIMITS:
        for n, row in enumerate(limit_values(p).tolist()):
            lines.append(f"{p} {n} " + " ".join(map(str, row)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", newline="\n")


def write_chance(path: Path) -> None:
    """Little-endian: window, then for n = 0..window and each feature: first, count, count floats. Below `first` the
    log is 0, and from first + count on it is the last float."""
    tail = cached(WINDOW, "cpu").tail.numpy().astype("<f4")
    with path.open("wb") as f:
        f.write(struct.pack("<i", WINDOW))
        for n in range(WINDOW + 1):
            for k in range(len(FEATURES)):
                row = tail[n, k]
                nonzero = np.flatnonzero(row != 0)
                first = int(nonzero[0]) if len(nonzero) else 0
                last = int(np.flatnonzero(row != row[-1])[-1]) + 1 if len(nonzero) and (row != row[-1]).any() else first
                part = row[first:last + 1]
                f.write(struct.pack("<ii", first, len(part)) + part.tobytes())


def write_rule_vectors(paths: list[Path]) -> None:
    """Pick sequences from dealers that provoke the rule, with what it said before and after each pick."""
    gen = torch.Generator().manual_seed(7)
    cases = []
    styles = {"uniform": [1] * 7, "snaky": [1, 1, 1, 4, 4, 1, 1], "starved": [0.1, 1, 1, 1, 1, 1, 1], "one": [30, 1, 1, 1, 1, 1, 1]}
    for p in (0.001, 0.003, 0.01):
        for name, w in styles.items():
            for polite in (False, True):  # polite: take a free pick when the drawn one would be penalized
                r = ChanceRules(1, cached(WINDOW, "cpu"), p, PICKS, carry=True)
                picks, would, left = [], [], []
                for _ in range(700):
                    ws = r.would_trigger()[0]
                    s = int(torch.multinomial(torch.tensor(w, dtype=torch.float), 1, generator=gen))
                    if polite and bool(ws[s]):
                        s = int((~ws).nonzero()[int(torch.randint(0, int((~ws).sum()), (1,), generator=gen))])
                    picks.append(s)
                    would.append(sum(int(x) << i for i, x in enumerate(ws.tolist())))
                    r.record(torch.tensor([s]))
                    left.append(int(r.left[0]))
                cases.append({"limit": p, "style": name, "polite": polite, "picks": "".join(map(str, picks)),
                              "would": would, "left": "".join(map(str, left))})
    text = json.dumps({"description": "The chance rule (sim/vectorized/chance.py), window 280, 3 penalty picks. Shapes 0..6 = "
                       "IOTSZJL. would[i]: bit s set if shape s would start a penalty at pick i; left[i]: penalty pieces left after it.",
                       "cases": cases}) + "\n"
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, newline="\n")


def export_net(net, context: int, out: Path, output: str) -> str:
    net = net.eval()
    n = torch.export.Dim("n", min=1, max=4096)
    prog = torch.onnx.export(net, (torch.zeros(80, 1, 24, 10), torch.zeros(80, context)), dynamo=True, opset_version=18,
                             external_data=False, verbose=False, input_names=["board", "ctx"], output_names=[output],
                             dynamic_shapes={"board": {0: n}, "ctx": {0: n}})
    prog.optimize()
    prog.save(str(out), external_data=False)
    return hashlib.sha256(out.read_bytes()).hexdigest()


@torch.no_grad()
def write_turns(path: Path, player, adversary, limit: float, cap: int, games: int = 6) -> tuple[np.ndarray, ...]:
    """Whole turns: what the game knows after a lock, the pick, and the placement the Player answers with."""
    names = "IOTSZJL"
    arena = G.Arena(V.reset(zen_rules(list(range(9001, 9001 + games))), "cpu"), PenaltyConfig(window=WINDOW, p_limit=limit, carry=True),
                    [(games, G.Net(adversary, avoid=True))], "cpu", cap)
    # A history as if from earlier matches, and a penalty in two of the games, so that both sides' picks are covered.
    gen = torch.Generator().manual_seed(3)
    for _ in range(400):
        arena.pen.record(torch.randint(0, SHAPES, (games,), generator=gen))
    turns, alive = [], torch.ones(games, dtype=torch.bool)
    for step in range(260):
        if step % 40 == 20:
            arena.pen.left[:2] = PICKS
        b, pen = arena.b, arena.pen
        first = b.pieces == 0
        would, turn = pen.would_trigger(), G.Turn(b, pen, pen.would_trigger(), arena.cap)
        q = arena.dealers[0][1].q(turn)
        pv = W.penalty_values(player, b, pen, cap)
        r = pen.recent
        before = [{"picks": "".join(str(int(r.hist[g, (int(r.total[g]) - int(r.n[g]) + i) % WINDOW])) for i in range(int(r.n[g]))),
                   "since": r.since[g].tolist(), "run": int(r.run[g]), "left": int(pen.left[g]),
                   "would": sum(int(x) << i for i, x in enumerate(would[g].tolist()))} for g in range(games)]
        d = arena.deal(lambda bb, rows: W.penalty_values(player, bb, arena.pen.take(rows), cap).argmax(1))
        b = arena.b
        s, aft, logit, _, _ = W.placements(player, b, arena.pen, cap)
        row = G.chosen_row(logit, s, aft, games)
        after = aft.after.take(row)
        for g in range(games):
            if not alive[g] or (step % 5 and step > 3 and before[g]["left"] == 0):
                continue
            rows = ["".join("." if c == 0 else "#" for c in line) for line in b.board[g, :40].tolist()]
            while rows and rows[-1] == "." * 10:
                rows.pop()
            mine = logit[aft.game == g]
            top = mine.sort(descending=True).values
            turns.append({
                "rows": rows, "pieces": int(b.pieces[g]), "cap": cap, "first": bool(first[g]),
                "active": names[int(b.piece[g]) - 1], "hold": names[int(b.hold[g]) - 1] if int(b.hold[g]) else None, **before[g],
                "q": None if first[g] else [round(x, 5) for x in q[g].tolist()],
                "penalty_values": None if first[g] else [round(x, 5) for x in pv[g].tolist()],
                "pick": names[int(V.queue_at(b, b.next_index)[g]) - 1],
                "filler": names[int(V.queue_at(b, b.next_index + 1)[g]) - 1] if int(b.hold[g]) == 0 else None,
                "logit": round(float(logit[row[g]]), 5), "margin": round(float(top[0] - top[1]), 5) if len(top) > 1 else 99.0,
                "candidates": len(mine),
                "after": ["".join("." if c == 0 else "#" for c in line) for line in after.board[g, :22].tolist()]})
        alive &= ~G.topped_out(after)
        arena.advance(after)
        if bool((~alive).any()):  # finished games go on from a fresh board but are no longer written
            arena.restart(~alive, torch.arange(games) + 777)
    path.write_text(json.dumps({
        "description": "Turns of simulated matches (train/adversary). The state after a lock: rows bottom-up, the piece about to spawn, hold, the "
                       "last picks and the rule's state; q: the Adversary's values; penalty_values: the Player's, for each shape as Next; "
                       "pick: what was dealt; then the Player's chosen placement: its logit, its lead on the second best, and the board after.",
        "limit": limit, "tolerance": 1e-3, "turns": turns}) + "\n", newline="\n")
    print(len(turns), "turns,", sum(t["left"] > 0 for t in turns), "in a penalty,", sum(t["hold"] is None for t in turns), "with an empty hold")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="train/adversary/checkpoints/player_w5.pt")
    ap.add_argument("--adversary", default="train/adversary/checkpoints/adversary_e7s1.pt")
    ap.add_argument("--limit", type=float, default=0.003)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--fork", default="game-mod/block-night")
    args = ap.parse_args()
    G.EXACT = True
    player, adversary = load_player(args.player), load_adversary(args.adversary)
    fork = Path(args.fork)
    write_limits(fork / "core/src/main/resources/match_limits.txt")
    write_chance(Path("export/match_chance.bin"))
    write_rule_vectors([VECTORS / "match_rule.json", fork / "core/src/test/resources/match_rule.json"])
    for role, net, context, path, out in (("player", player, W.CONTEXT, args.player, "value"),
                                          ("adversary", adversary, adversary.context, args.adversary, "values")):
        onnx = Path(f"export/match_{role}.onnx")
        sha = export_net(net, context, onnx, out)
        onnx.with_suffix(".json").write_text(json.dumps({
            "name": onnx.stem, "role": role, "mode": "adversary", "context": context, "reward": "win", "gamma": 1.0,
            "checkpoint": Path(path).as_posix(), "sha256": sha}, indent=1) + "\n", newline="\n")
        print(onnx, onnx.stat().st_size, "context", context)
    write_turns(VECTORS / "match_turns.json", player, adversary, args.limit, args.cap)


if __name__ == "__main__":
    main()
