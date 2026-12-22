"""Export a Marquee Board value net (train/marquee_board, ADR 0011) to ONNX for the phone.

Writes the .onnx, a .json sidecar with what the phone needs to play it (mode "marquee_board", the tape and
the reward's weights), and parity vectors: network values (testdata/vectors/value_<tag>.json) and, with
--engine, the simulator's placements and rewards for the Kotlin port (testdata/vectors/marquee_board.json).

    python -m export.export_marquee_board --checkpoint runs/marquee_board/best.pt --out export/value_marquee_board.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train.marquee_board import sim as S
from train.marquee_board.font import HEIGHT, MESSAGE, RAIL, TEXT_TOP, Tape
from train.marquee_board.train import CONTEXT, ROWS, MarqueeNet, Target, choose, encode, rewards

OPSET = 17
TOLERANCE = 1e-3


def load(path: str) -> tuple[MarqueeNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    net = MarqueeNet(cfg["channels"], cfg["hidden"]).eval()
    net.load_state_dict(ckpt["model"])
    return net, cfg


def export(net: MarqueeNet, out: Path) -> None:
    board = torch.zeros(64, 2, ROWS, S.W)
    ctx = torch.zeros(64, CONTEXT)
    torch.onnx.export(net, (board, ctx), str(out), input_names=["board", "ctx"], output_names=["value"],
                      dynamic_axes={"board": {0: "n"}, "ctx": {0: "n"}, "value": {0: "n"}}, opset_version=OPSET,
                      dynamo=False)


def spec(cfg: dict) -> dict:
    rows = ["".join("1" if c else "0" for c in r) for r in Tape(cfg.get("message", MESSAGE), cfg["spacing"]).rows]
    return {"tape_bottom_up": rows, "band": [TEXT_TOP - cfg.get("frame", 0), TEXT_TOP + HEIGHT + cfg.get("frame", 0)], "rail": RAIL, "clear_rows": S.CLEAR_ROWS,
            "margin": cfg["margin"], "gap": cfg["gap"], "missing": cfg["missing"], "cleared": cfg["cleared"]}


def _rows(board: torch.Tensor, rows: int) -> list[str]:
    return ["".join("#" if bool(board[y, x]) else "." for x in range(S.W)) for y in range(rows)]


@torch.no_grad()
def play(net, cfg, seeds: list[int], pieces: int, every: int):
    """Greedy games from the start of the tape; yields (state, afterstates, rewards, encoded) every few moves."""
    tgt = Target(cfg["spacing"], "cpu", cfg.get("message", MESSAGE))
    b = S.reset(torch.tensor(seeds, dtype=torch.int64))
    phase = torch.zeros(len(seeds), dtype=torch.int64)
    for i in range(pieces):
        aft = S.afterstates(b)
        g = aft.game
        board, ctx = encode(aft.after, tgt.window(phase[g], aft.after.zen_clears))
        r = rewards(cfg, tgt, phase[g], aft.pre, aft.after)
        v = net(board, ctx)
        if i % every == 0:
            yield b, aft, r, board, ctx, v
        pick = choose(aft, r + cfg["gamma"] * v, b.n)
        b = S.where(pick >= 0, aft.after.take(pick.clamp(min=0)), b)


def engine_vectors(net, cfg, path: Path) -> None:
    cases = []
    for b, aft, r, *_ in play(net, cfg, [11, 22], 700, 35):
        for gi in range(b.n):
            m = aft.game == gi
            nx = len(S.XS)
            queue = [int(S.piece_at(b.seed[gi:gi + 1], b.next_index[gi:gi + 1] + k)) for k in range(3)]
            places = []
            for k in m.nonzero().flatten().tolist():
                pre, after = aft.pre.take(torch.tensor([k])), aft.after.take(torch.tensor([k]))
                cx, cy, ok = S.cells(pre.piece, pre.rot, pre.x, pre.y)
                cells = sorted([int(x), int(y)] for x, y, o in zip(cx[0], cy[0], ok[0]) if o)
                places.append({"hold": int(aft.slot[k]) // (4 * nx) == 1, "cells": cells, "reward": round(float(r[k]), 4),
                               "zen": int(after.zen_clears), "next": int(after.piece), "lines": int(after.lines - b.lines[gi]),
                               "rows": _rows(after.board[0], ROWS)})
            cases.append({"board": _rows(b.board[gi], S.H), "piece": int(b.piece[gi]), "x": int(b.x[gi]), "y": int(b.y[gi]),
                          "hold": int(b.hold[gi]), "hold_used": bool(b.hold_used[gi]), "queue": queue,
                          "zen": int(b.zen_clears[gi]), "placements": places})
    path.write_text(json.dumps({
        "description": "Marquee Board positions (board rows bottom first, '#' filled; pieces by index in "
                       "MarqueeBoard.NAMES; hold 12 = empty; queue = the next 3 pieces) -> every hard-drop "
                       "placement: whether it holds, the cells it lands on, its reward, and the position after "
                       "it locks (scrolls, next piece, lines, rows 0..43).",
        **spec(cfg), "gamma": cfg["gamma"], "cases": cases}) + "\n")
    print(path, len(cases), "positions")


def main() -> None:
    import onnxruntime as ort  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--message", help="play this message instead of the one the model was trained on")
    ap.add_argument("--engine", action="store_true", help="also write testdata/vectors/marquee_board.json")
    args = ap.parse_args()
    out = Path(args.out)
    tag = args.tag or out.stem.removeprefix("value_")
    net, cfg = load(args.checkpoint)
    if args.message:
        cfg = {**cfg, "message": args.message}
    export(net, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    sidecar = {"name": out.stem, "mode": "marquee_board", "reward": "marquee_board", "context": CONTEXT, "planes": 2,
               "rows": ROWS, "width": S.W, "gamma": cfg["gamma"], **spec(cfg),
               "checkpoint": Path(args.checkpoint).as_posix(), "sha256": sha}
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=1) + "\n")

    boards, ctxs = [], []
    for _, _, _, board, ctx, _ in play(net, cfg, [101, 202], 400, 20):
        boards.append(board[::37]), ctxs.append(ctx[::37])
    boards, ctxs = torch.cat(boards), torch.cat(ctxs)
    with torch.no_grad():
        expected = net(boards, ctxs).numpy()
    cases = [{"occupancy": _rows(bd[0], ROWS), "target": _rows(bd[1], ROWS), "ctx": [int(c) for c in cx.tolist()],
              "value": round(float(v), 6)} for bd, cx, v in zip(boards, ctxs, expected)]
    Path(f"testdata/vectors/value_{tag}.json").write_text(json.dumps({
        "description": "Marquee Board value-net parity: occupancy and target planes (rows 0..43 bottom first), "
                       "context (next, hold, hold used) and the PyTorch fp32 value.",
        "model_sha256": sha, "tolerance": TOLERANCE, "cases": cases}) + "\n")
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"board": boards.numpy(), "ctx": ctxs.numpy()})[0]
    err = float(np.abs(got - expected).max())
    print(json.dumps({"onnx": str(out), "bytes": out.stat().st_size, "vectors": len(cases), "max_abs_err": err}))
    assert err < TOLERANCE, f"parity failed: {err}"
    if args.engine:
        engine_vectors(net, cfg, Path("testdata/vectors/marquee_board.json"))


if __name__ == "__main__":
    main()
