"""Phase 4: the exported ONNX model matches the PyTorch checkpoint on the shared parity vectors."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ort = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "export" / "value_v1.onnx"
VECTORS = ROOT / "testdata" / "vectors" / "value_v1.json"
CKPT = ROOT / "train" / "value_rl" / "checkpoints" / "v1.pt"


def _inputs():
    data = json.loads(VECTORS.read_text())
    boards = np.array([[[[c == "#" for c in row] for row in case["rows_bottom_up"]]] for case in data["cases"]],
                      dtype=np.float32)
    ctx = np.array([case["ctx"] for case in data["cases"]], dtype=np.float32)
    expected = np.array([case["value"] for case in data["cases"]], dtype=np.float32)
    return data, boards, ctx, expected


def test_onnx_is_small():
    assert ONNX.stat().st_size < 2_000_000


def test_onnx_matches_vectors():
    data, boards, ctx, expected = _inputs()
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    got = sess.run(["value"], {"board": boards, "ctx": ctx})[0]
    assert np.abs(got - expected).max() < data["tolerance"]


def test_vectors_match_checkpoint():
    from export.export_onnx import load  # noqa: PLC0415

    data, boards, ctx, expected = _inputs()
    net, _ = load(CKPT)
    with torch.no_grad():
        got = net(torch.from_numpy(boards), torch.from_numpy(ctx)).numpy()
    assert np.abs(got - expected).max() < data["tolerance"]


def test_onnx_batch_sizes():
    """One afterstate, a typical piece (~40) and the 88-slot maximum all run and agree row by row."""
    _, boards, ctx, _ = _inputs()
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    full = sess.run(["value"], {"board": boards[:88], "ctx": ctx[:88]})[0]
    for k in (1, 40, 88):
        part = sess.run(["value"], {"board": boards[:k], "ctx": ctx[:k]})[0]
        assert np.allclose(part, full[:k], atol=1e-5)
