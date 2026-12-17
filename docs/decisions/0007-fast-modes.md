# ADR 0007: Two fast modes: screen recording, and an optional game API

Status: accepted, 2026-12-16

## Context

With AccessibilityService screenshots (at most ~3 a second) and 100 ms per tap, the agent places about one
piece a second and starts misplacing pieces at Zen speed 9–10. Jonathan asked for both a faster
screen-based mode and a way for the game to expose its board and controls directly.

## Decision

1. **Screen recording (the game stays unmodified).** With the person's consent, MediaProjection mirrors the
   screen into an ImageReader, giving a frame whenever the screen changes. Frames are stamped with their
   arrival time (the S22's image timestamps matched no usable clock). The agent skips frames older than its
   last tap or still showing the board from before its drop, and works out the next move during the spawn
   delay from its own prediction, used only when the next frame matches it exactly. Taps stay one per
   gesture: multi-stroke gestures lost taps on the S22. Screenshots remain the fallback.
2. **Game API (optional modded build, `game-mod/`).** A ~100-line patch adds a bound service to Block
   Night, protected by a signature permission, that publishes the game state on every spawn and phase
   change and feeds commands into `GameSession.command`, the buttons' own input path. The modded build has
   its own application id and installs beside the F-Droid one. The game publishes once per spawn, lock and
   phase change (publishing every row made the agent's answers stale), and drops answers to old states.
   The agent uses the API while that build is in front and in play, including through spawn and
   line-clear delays, and the screen agent for everything else (result sheet, pause, menus).

## Consequences

- Measured on the S22: about 1 piece/s with screenshots, about 4.2 pieces/s through the API. Screen
  recording is limited by the redraw and capture between moves, so the API is the fast path.

- Mode 2 departs from the brief's premise (an unmodified game read through the screen), so it is a
  separate, opt-in build; the main results and the sim-to-real work still use mode 1 or the screenshot mode.
- Both modes make the same decisions as the screenshot mode (tested on the simulated phone and a simulated
  API: identical games for the same seed).
- Mode 1 needs consent every time the agent starts, and Android shows its recording indicator.
