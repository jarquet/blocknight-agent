# ADR 0008: Several models on the phone, chosen in the app or over adb

Status: accepted, 2026-12-17

## Context

Marathon points training produces models that differ from v1 in more than their weights: they read two
more inputs (back-to-back and combo, context 18) and were trained on a points reward, so the move search
must score immediate rewards in points (points / (100 × level)) rather than lines. Jonathan wants to pick
which model plays on the phone, and Claude Code needs to swap models for a task without rebuilding the APK.

## Decision

- **A sidecar per model.** `export/export_onnx.py` writes `<name>.json` beside `<name>.onnx` with the
  context size, reward, gamma and mode. The phone reads it into a `ModelSpec`, which sets the encoder width
  and the reward the search adds to the model's value. A model without a sidecar is treated as v1 (16
  inputs, lines).
- **Two sources.** Every `export/*.onnx` (+ `.json`) is bundled into the APK at build time; more can be
  installed into the app's `files/models/` with `tools/phone_model.py install` (adb push, then `run-as cp`).
- **One file names the active model**: `files/models/active.txt`. The app's Model menu writes it, and so
  does `tools/phone_model.py use <name>`. The service checks the file every 3 s and swaps the model between
  moves, so a model can change mid-game without stopping play. An unknown name falls back to `value_v1`.
- **The game API sends `b2b` and `combo`.** Over the screen, back-to-back and combo are carried forward
  from the agent's own predictions.

## Consequences

- Adding a model needs no app change: export it, then `install --use`.
- `run-as` only works on a debuggable build, which is what we install. A release build would need another
  way in (for example a broadcast).
