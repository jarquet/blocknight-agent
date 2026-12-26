# ADR 0009: A quick search for off-plan moves at high levels

Status: accepted, 2026-12-18

## Context

Both lost Marathon games (101k lines on 2026-12-17, 5,954 lines with the points model on 2026-12-18) ended
the same way. One move came late, its piece landed somewhere else, and the agent's plan for the next piece no
longer matched the board. Each move after that was searched with the piece already in play. On the S22 a full
search takes about 70 ms (about 16 ms finding placements, 50 ms in the model for ~35 placements), and 200+ ms
once the phone lowers its CPU clocks. At level 15 a piece falls about 142 rows a second, so it fell much of
the well during the search, landed wrong again, and the stack topped out within seconds. Running the model on
1 thread instead of 4 was slower (about 88 ms).

## Decision

- From level 10 (or Zen speed 10) up, a move that is off plan uses a **quick search**. The linear
  baseline's hand-made features (train/baseline_cem, ported to `Heuristic.kt`) score every placement in
  microseconds; the model then chooses among the best 12 (6 until 2026-12-25: in 64 simulated games of 100,000 pieces, 6 matched the full search on 90.0% of moves and 12 on 97.4%; every size survived). Planned moves are unchanged.
- The features match `features.py` on 5,258 placements (`testdata/vectors/heuristic.json`,
  `scripts/make_heuristic_vectors.py`). On those positions the quick search picks the full search's move
  in 90 of 120.
- **Planning ahead adapts too.** On a hot phone the full search grew to 130–300 ms, longer than the gap
  between pieces, so the plan itself came late. At level 10+ planning switches to the quick search while
  full searches average over 120 ms, and tries a full one every 20 moves to switch back.
- **Housekeeping left the move thread.** Once a second the agent asked Android which app is in front; on a
  hot phone that took 110–210 ms, and a piece that appeared meanwhile fell all that time. The check and
  the 30 s stats log now run on a background thread.
- **Planning runs on a background thread.** Game-side timing showed that at level 15 the next piece
  appears almost as soon as the last one locks, so planning ahead sat on the critical path: the next state
  waited behind it (up to 300 ms when hot). The plan now runs on its own thread; a move uses it if it is
  ready within 15 ms (any time below level 10) and otherwise searches quickly at once, cancelling the plan.
- **No spinning, higher priorities.** ONNX Runtime's worker threads no longer spin between runs, the thread
  that receives the game's messages runs at display priority, and the playing thread just below it.
- **The game reports timing.** Each state carries the game's frame interval, when it was published, and for
  the previous piece when the agent's commands arrived and how far the piece had fallen. The agent logs
  every 30 s where the time went (game to agent, waiting to start, agent, agent to game).
- Every search is timed. Every 30 s the log gives the count, average, split (placements vs model), maximum
  and number over 50 ms for each kind (ahead, now, quick), and each off-plan search is logged on its own.

## Consequences

- An off-plan move took about 45 ms on the warm S22 (about 25 ms placements and features, 18 ms model),
  against 70–110 ms for the full search at the same time.
- About a quarter of off-plan moves differ from what the full search would pick. Those moves are rare
  (a few per hour), so the cost in points is small next to losing the game.
- Test games on the S22 after 75 minutes of continuous play (thermal status light to moderate, battery
  39–41 °C) still topped out within minutes (2,153, 440 and 331 lines), with pieces landing off plan even
  when searches took 25–45 ms. Heat slows more than the search; see the follow-ups in the thread.
- At "severe" heat (battery 44.5 °C) Samsung moves the agent's process into its "abnormal" CPU group:
  only the 4 slow cores and a background CPU share, while the game stays in "top-app". The game's message
  then takes about 180 ms to reach the agent (5 ms otherwise), which no change inside the app can undo.
- The search still starts from where the piece was seen; it does not yet allow for the rows the piece
  falls during the search.
