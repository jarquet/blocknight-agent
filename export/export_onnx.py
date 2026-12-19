"""Export a value-net checkpoint to ONNX, write parity vectors, and check parity and CPU latency (ADR 0005).

    python -m export.export_onnx --checkpoint train/value_rl/checkpoints/v1.pt --out export/value_v1.onnx

Writes:
  <out>                               the ONNX model: inputs board (N,1,24,10) f32, ctx (N,16 or 18) f32; output value (N,)
  <out minus .onnx>.json              what the phone needs to play it: context size, reward (lines or points),
                                      gamma, and the mode it was trained for. Every .onnx in export/ ships in the app.
  testdata/vectors/value_<tag>.json   real afterstates from simulated games with the PyTorch fp32 outputs, for
                                      the ONNX parity test here and the Kotlin parity test in Phase 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from eval.harness import marathon_rules, step_reward, zen_rules
from sim.vectorized import env as V
from train.value_rl.model import ROWS, ValueNet, encode

OPSET = 18  # ONNX Runtime has supported opset 18 since 1.14 (2023), Android included
TOLERANCE = 1e-4  # absolute, on values of order 1..100 (discounted future lines)


def load(checkpoint: str | Path) -> tuple[ValueNet, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    planes = ckpt["model"]["conv.0.weight"].shape[1]  # 2 for the marquee (occupancy + target)
    net = ValueNet(cfg["channels"], cfg["hidden"], cfg.get("context", 16), planes=planes).eval()
    net.load_state_dict(ckpt["model"])
    return net, cfg


def export(net: ValueNet, out: Path) -> None:
    board = torch.zeros(80, net.planes, ROWS, V.W)
    ctx = torch.zeros(80, net.context)
    n = torch.export.Dim("n", min=1, max=4096)
    prog = torch.onnx.export(
        net, (board, ctx), dynamo=True, opset_version=OPSET, external_data=False, verbose=False,
        input_names=["board", "ctx"], output_names=["value"],
        dynamic_shapes={"board": {0: n}, "ctx": {0: n}},
    )
    prog.optimize()
    prog.save(str(out), external_data=False)


def sample_afterstates(seeds: list[int], pieces: int, net: ValueNet, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Afterstates seen while the net itself plays a few games, so boards look like real play."""
    if net.planes == 2:
        return _marquee_afterstates(seeds, pieces, net, cfg)
    b = V.reset((marathon_rules if cfg.get("mode") == "marathon" else zen_rules)(seeds))
    boards, ctxs = [], []
    with torch.no_grad():
        for _ in range(pieces):
            s, aft = V.valid_afterstates(b)
            board, ctx = encode(aft.after, net.context)
            boards.append(board[::41]), ctxs.append(ctx[::41])  # a spread of candidates, not all ~40
            v = net(board, ctx)
            reward = step_reward(b, aft, cfg.get("reward", "lines"))
            q = torch.where(aft.after.outcome >= 10, reward, reward + 0.99 * v)
            dense = torch.full(s.valid.shape, float("-inf"))
            dense[aft.game, aft.slot] = q
            b = V.step(b, dense.argmax(1), s)
    return torch.cat(boards).numpy(), torch.cat(ctxs).numpy()


def _marquee_afterstates(seeds, pieces, net, cfg):
    from train.marquee.train import Target, planes, rewards  # noqa: PLC0415

    tgt = Target(cfg["spacing"], "cpu")
    b = V.reset(zen_rules(seeds))
    phase = torch.zeros(len(seeds), dtype=torch.int64)  # the phone starts each game at the start of the tape
    boards, ctxs = [], []
    with torch.no_grad():
        for _ in range(pieces):
            s, aft = V.valid_afterstates(b)
            g = aft.game
            board, ctx = planes(aft.after, tgt.window(phase[g], aft.after.zen_clears), net.context)
            boards.append(board[::41]), ctxs.append(ctx[::41])
            q = rewards(cfg, tgt, phase[g], aft.pre, aft.after) + cfg["gamma"] * net(board, ctx)
            dense = torch.full(s.valid.shape, float("-inf"))
            dense[g, aft.slot] = q
            b = V.step(b, dense.argmax(1), s)
    return torch.cat(boards).numpy(), torch.cat(ctxs).numpy()


def marquee_spec(cfg: dict) -> dict:
    """What the phone needs to build the marquee: the tape and the reward's weights (train/marquee)."""
    from train.marquee.font import RAIL, TEXT_TOP, Tape  # noqa: PLC0415

    rows = ["".join("1" if c else "0" for c in r) for r in Tape(spacing=cfg["spacing"]).rows]
    return {"tape_bottom_up": rows, "band": [TEXT_TOP, TEXT_TOP + 5], "rail": RAIL,
            "margin": cfg["margin"], "gap": cfg["gap"], "missing": cfg["missing"], "cleared": cfg["cleared"]}


def write_vectors(path: Path, boards: np.ndarray, ctxs: np.ndarray, values: np.ndarray, model_sha: str) -> None:
    cases = []
    for bd, c, v in zip(boards, ctxs, values, strict=True):
        rows = ["".join("#" if x else "." for x in bd[0, r]) for r in range(ROWS)]  # row 0 = bottom
        case = {"rows_bottom_up": rows, "ctx": [round(float(x), 3) for x in c], "value": round(float(v), 6)}
        if bd.shape[0] > 1:  # the marquee's target plane
            case["target_bottom_up"] = ["".join("#" if x else "." for x in bd[1, r]) for r in range(ROWS)]
        cases.append(case)
    path.write_text(json.dumps({
        "description": "Value-net parity vectors: encoded afterstates and the PyTorch fp32 output. "
                       "ctx = one-hot next piece (I,O,T,S,Z,J,L order of piece ids 1..7), one-hot hold "
                       "(index 0 = empty), hold_used; with 18 inputs also back-to-back and "
                       "min(combo + 1, 10) / 10.",
        "model_sha256": model_sha, "tolerance": TOLERANCE, "cases": cases}, indent=0))


def latency_ms(model_path: Path, context: int, k: int = 80, repeats: int = 200, planes: int = 1) -> dict[str, float]:
    import onnxruntime as ort  # noqa: PLC0415

    res = {}
    for threads in (1, 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        feed = {"board": (np.random.rand(k, planes, ROWS, V.W) < 0.4).astype(np.float32),
                "ctx": np.zeros((k, context), np.float32)}
        for _ in range(20):
            sess.run(None, feed)
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t) * 1000)
        res[f"threads_{threads}_median_ms"] = round(float(np.median(times)), 3)
        res[f"threads_{threads}_p95_ms"] = round(float(np.percentile(times, 95)), 3)
    return res


def main() -> None:
    import onnxruntime as ort  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", help="parity vectors go to testdata/vectors/value_<tag>.json; "
                    "default: the output name without 'value_'")
    args = ap.parse_args()
    out = Path(args.out)
    tag = args.tag or out.stem.removeprefix("value_")
    net, cfg = load(args.checkpoint)
    export(net, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    spec = {"name": out.stem, "context": net.context, "reward": cfg.get("reward", "lines"),
            "gamma": cfg["gamma"], "mode": cfg.get("mode", "zen"), "checkpoint": Path(args.checkpoint).as_posix(),
            "sha256": sha}
    if net.planes == 2:
        spec.update(reward="marquee", mode="zen", planes=2, **marquee_spec(cfg))
    out.with_suffix(".json").write_text(json.dumps(spec, indent=1) + "\n")

    # Seeds for vectors come from outside the eval seed range (any fixed values are fine).
    boards, ctxs = sample_afterstates([101, 202, 303, 404], 60, net, cfg)
    with torch.no_grad():
        expected = net(torch.from_numpy(boards), torch.from_numpy(ctxs)).numpy()
    write_vectors(Path("testdata/vectors") / f"value_{tag}.json", boards, ctxs, expected, sha)

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"board": boards, "ctx": ctxs})[0]
    err = float(np.abs(got - expected).max())
    report = {"onnx": str(out), "bytes": out.stat().st_size, "sha256": sha, "opset": OPSET,
              "vectors": len(expected), "max_abs_err": err, "onnxruntime": ort.__version__,
              **latency_ms(out, net.context, planes=net.planes)}
    print(json.dumps(report, indent=1))
    assert err < TOLERANCE, f"parity failed: {err}"


if __name__ == "__main__":
    main()
