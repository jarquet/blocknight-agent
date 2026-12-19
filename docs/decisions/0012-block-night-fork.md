# 0012. The modified Block Night lives in a public fork

Date: 2026-12-19. Status: accepted. Supersedes the patch file of ADR 0007.

## Context

The agent API build (ADR 0007) started as a small patch, `game-mod/agent-api.patch`, applied to a clone
of Block Night 0.3.10. Marquee Board (ADR 0011) grew it to about 1,000 lines across 19 files, with a bug
fix on top. A patch that size has no history, is awkward to change (edit the clone, regenerate the diff)
and would break silently when Block Night moves on.

## Decision

- The modified game is the public fork [jarquet/block-night](https://github.com/jarquet/block-night),
  branch `agent-api`: Block Night 0.3.10 plus "Add an agent API" and "Add Marquee Board". Its `main`
  follows SyscallBrain/block-night.
- This repository checks it out as the submodule `game-mod/block-night`, pinned to a commit of that
  branch. The patch file is gone.
- A new Block Night release comes in by merging its tag into `agent-api`, then moving the pin.
- The fork keeps Block Night's MIT license and credit. Marquee Board stays in the fork only: it exists
  for this project's models. Changes useful to Block Night itself may go upstream as separate, focused
  pull requests from branches off upstream `main`, following its CONTRIBUTING.md.

## Consequences

Changes to the game are ordinary commits on the fork, reviewed and pushed there; a change to the game
and the agent together needs a commit in each and a submodule bump here.
