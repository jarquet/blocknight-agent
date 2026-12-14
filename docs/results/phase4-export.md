# Phase 4 results: export

Exported model: `export/value_v1.onnx` (878,164 bytes, opset 18, from `train/value_rl/checkpoints/v1.pt`).
Regenerate with `python -m export.export_onnx --checkpoint train/value_rl/checkpoints/v1.pt --out export/value_v1.onnx`.
Method: ADR 0005.

## Done-when checks

| Check | Bar | Result |
|---|---|---|
| Size | under ~2 MB | 0.88 MB |
| Parity, ONNX vs PyTorch fp32 | within tolerance | max abs error 7.6e-6 over 299 afterstates (tolerance 1e-4) |
| 80 afterstates, desktop CPU | under 10 ms | 6.8 ms median, 8.8 ms p95 on 1 thread; 1.9 ms median on 4 threads |

Latency: ONNX Runtime 1.32.0, CPU execution provider, on the dev PC (Windows 11).

## fp32 evaluation of v1

Phase 3 evaluated v1 with bf16 on the GPU. The phone runs fp32, so v1 was re-run in fp32 on the same
100 eval seeds (`python -m eval.harness --checkpoint ... --fp32`):

| | Clean | 5% misplays | 10% misplays |
|---|---|---|---|
| Baseline | 100/100 | 100/100 | 770 lines |
| v1, bf16 (Phase 3) | 100/100 | 100/100 | 1,980 lines, 20 capped |
| v1, fp32 (as on the phone) | 100/100 | 100/100 | 2,653 lines, 36 capped |

fp32 plays better at 10% misplays. bf16 keeps only about 3 significant digits, which is coarse when
candidate values differ by small amounts. Each figure is one run with one noise draw, so the size of the
gap is uncertain, but the deployed precision is at least as good as the one that passed Phase 3.
