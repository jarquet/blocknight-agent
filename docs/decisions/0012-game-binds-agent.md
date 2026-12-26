# ADR 0012: The game binds to the agent, so the agent gets the fast cores

## Context

On 2026-12-25 a 3.5-billion-point Marathon run topped out in direct sun. Under throttling the game's state
reached the agent 50-70 ms late (2 ms when cool) and the agent's own search took 140-170 ms. Reproduced by
heating the phone with 8 busy loops over adb, then stopping them and playing: the game topped out in about
2 minutes, with messages 66-160 ms late even when the agent's work took 17-26 ms.

The cause: Samsung schedules the agent (a foreground service, process state 4) in sched group 5 and the
cpuset "moderate", which is cores 0-3, the small cores that throttling slows most. The game, on screen, is
in top-app (cores 0-7).

## Decision

- The agent has a do-nothing `GameLinkService` (action `pt.tiago.blocknight.api.AGENT_LINK`). When an agent
  registers with the API build of the game, the game binds to that service in the agent's package
  (`BIND_AUTO_CREATE | BIND_IMPORTANT`) and unbinds when the agent leaves. Bound by the app on screen, the
  agent is scheduled with it: cpuset top-app during play (checked with /proc/<pid>/cpuset).
- While the phone throttles (thermal status light or worse, or the big or prime cluster capped under 90%),
  planning ahead at high levels uses the quick search only (ADR 0009), with a minute's hold after it clears.
- Points and Zen models run on 2 threads instead of 4.

## Result (same heat-then-play test)

- Full search 19 ms (66 ms before), quick 9 ms; moves 4-11 ms on average.
- Game to agent 4 ms (66-160 ms before); commands reach the game about 22 ms after a piece appears.
- No late plans while throttled (light to moderate); the game kept going after the phone cooled.

A long sunny window is still the real test: the heat test throttles for only a few minutes.
