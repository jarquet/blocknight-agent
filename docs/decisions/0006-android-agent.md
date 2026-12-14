# ADR 0006: How the Android agent sees and acts

Status: accepted, 2026-12-14

## Decision

- **Screen state from accessibility text, board from pixels.** Block Night exposes every on-screen string
  ("Run over", "Try again", "Paused", the pad labels) in the accessibility tree (rules-spec §13), so
  PLAYING / GAME_OVER / PAUSED / MENU / UNKNOWN are decided from text. Pixels are parsed only for the
  well, hold and next boxes.
- **Calibration** is found automatically on the first frame with an empty lower well (a new game):
  the longest run of well background on one row gives the well's left edge and the cell pitch (rounded
  to whole pixels, as the game sizes cells); walking up column 0 gives the top. It is stored, and every
  later frame is checked against the frame line (grey, or red in danger) before parsing. Hold and next
  boxes are placed relative to the well in cell units, as measured on the S22.
- **Cells are classified by colour**: each piece has its own colour, sampled at (0.3, 0.5) of the cell
  (off the centre mullion). The ghost reads as empty. Anything that matches no colour (the countdown digit,
  an overlay) makes the frame unparseable, and the agent looks again.
- **The active piece** is found at its spawn column in rotation 0, the highest position whose visible
  cells all show its colour. The agent acts right after spawn, so the piece has fallen at most a row or two
  at speed 1.
- **The engine's queue** is what the phone shows: the active piece, then the 3 previews. That is enough
  for every afterstate, including a hold from an empty slot.
- **Inputs** are 50 ms taps with 50 ms gaps on the Buttons-mode pad, positions taken from the pad's
  accessibility nodes (falling back to the S22 measurements). Before the first tap and again before Drop,
  the agent re-checks that the game screen is showing, because "Free play" on the result sheet sits where
  Drop is.
- **Checks**: after each placement the agent predicts the next board; a different observed board counts as
  a mismatch (an input or parse error) and the observed board is used from then on.

## Consequences

- The whole decision loop is plain Kotlin and runs on the JVM against the goldens and a simulated phone;
  only the thin AccessibilityService needs the device.
- The calibration constants (palette, side-box offsets, default button positions) are S22-specific.
  A different phone or app theme needs new goldens.
