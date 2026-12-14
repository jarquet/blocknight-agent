# ADR 0005: Export the value net to ONNX (opset 18) for ONNX Runtime Android

Status: accepted, 2026-12-14

## Context

Phase 4 needs the Phase 3 value net in a format that the Android app can run on the CPU, offline, with
parity against the PyTorch model and under 10 ms for a batch of 80 afterstates on a desktop CPU.

## Decision

- **Format: ONNX, run with ONNX Runtime Android** (`com.microsoft.onnxruntime:onnxruntime-android`),
  CPU execution provider. The model uses only Conv, Relu, Reshape, Concat, Gemm and Squeeze, which every
  runtime supports.
- **Exporter: `torch.onnx.export(dynamo=True)`, opset 18.** The older TorchScript exporter is
  deprecated in current PyTorch. ONNX Runtime has supported opset 18 since 1.14 (2023).
- **Interface:** inputs `board` (n, 1, 24, 10) float32 (row 0 = bottom, 1 = filled) and `ctx` (n, 16)
  float32 (one-hot next piece by id 1..7 = I, O, T, S, Z, J, L; one-hot hold with index 0 = empty;
  hold_used). Output `value` (n). The batch size n is dynamic, so the app scores all candidate
  placements of a piece in one call.
- **fp32 weights, no quantization.** The file is 0.88 MB, under the 2 MB budget, and the network is
  fast enough without it. Training evaluated in bf16 on the GPU; the phone runs fp32, so v1 was also
  re-evaluated in fp32 (results in `docs/results/phase4-export.md`).
- **Parity vectors:** `testdata/vectors/value_v1.json` holds 299 afterstates collected while the
  model plays, with the PyTorch fp32 outputs. `tests/test_export.py` checks the ONNX file and the
  checkpoint against them (tolerance 1e-4), and the Kotlin app will check against the same file in
  Phase 5.
- `export/export_onnx.py` regenerates the model and the vectors, and prints a parity and latency report.

## Alternatives considered

- **LiteRT (TFLite).** Also runs well on Android, but converting from PyTorch adds a step
  (ai-edge-torch or ONNX → TF) without benefit at this model size.
- **Int8 quantization.** Not needed for size or speed; it would add a parity risk. Revisit only if the
  phone is slower than expected.
