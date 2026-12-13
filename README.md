# tetris_machine

A Tetris-playing agent trained on DGX Sparks and deployed to an offline Samsung Galaxy S22, where it plays an unmodified open-source Tetris clone through the screen. See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for the full plan.

## Dev setup

```
uv sync
uv run pytest
```

## Layout

- `docs/`: rules spec, calibration notes, ADRs (`docs/decisions/`)
- `sim/reference/`: pure-Python rules (source of truth); `sim/vectorized/`: batched GPU sim
- `train/`, `eval/`, `export/`: training, evaluation, ONNX export
- `testdata/vectors/`: shared JSON rule vectors (Python ↔ Kotlin); `testdata/screens/`: golden screenshots
- `android/`: Kotlin AccessibilityService app
- `docker/`, `scripts/`
