package dev.blocknightagent.core

/** The game's state as the modded game's agent API reports it (game-mod/README.md). */
data class ApiState(
    val seq: Long,
    val phase: String,            // PLAYING, PAUSED, COUNTDOWN, RESULT
    val mode: String,             // the game's Mode: CAMPAIGN, MARATHON, SPRINT, ULTRA, ZEN
    val level: Int,               // the current level (Marathon) or speed
    val board: IntArray,          // 10 x 40, bottom-up, 0 = empty, 1..7 = piece codes
    val active: Rules.Piece?,
    val hold: PieceType?,
    val holdUsed: Boolean,
    val next: List<PieceType>,
    val pieces: Int,
    val lines: Int,
    val backToBack: Boolean? = null,  // null from a game build that does not send them
    val combo: Int? = null,
    val timing: GameTiming? = null,   // from a game build that reports it
    val zenClears: Int = 0,           // Zen clears so far this game (aligns the marquee's tape)
    val marquee: MarqueeBoard.State? = null,
    val outcome: String? = null,      // how the game ended, as the game words it  // a Marquee Board game (then `board` and `active` are unused)
    val publishedAt: Long = 0,        // SystemClock.uptimeMillis when the game sent it (0: not reported)
    val receivedAt: Long = 0,         // and when this app received it
    val match: Match.Info? = null,    // a Player vs Adversary match
)

/**
 * The game's own timing of the previous answer: from publishing that piece's state to receiving the agent's
 * commands, in ms and 60 Hz ticks, the piece's row at both moments, and the game's recent frame interval.
 */
data class GameTiming(val frameMs: Double, val answerMs: Long, val answerTicks: Long, val publishedY: Int, val answeredY: Int,
                      val answeredAt: Long = 0)

/** The modded game's API: wait for a state other than [afterSeq] (newer, or from a restarted game), send commands (by Block Night's Command names). */
interface GameApi {
    val connected: Boolean
    fun await(afterSeq: Long, timeoutMs: Long): ApiState?
    fun send(seq: Long, commands: List<String>)
    /** Player vs Adversary: the odds of the seven shapes for queue position [position]; the game draws one. */
    fun pick(position: Int, odds: DoubleArray) {}
}

/**
 * Plays through the game API instead of the screen: no parsing and no taps. The commands go through the
 * game's own input path, the one its buttons use, and all of a piece's commands land in one tick.
 * It handles only the PLAYING phase; [step] returns false otherwise, and the screen agent takes over
 * (result sheet, pause, menus).
 */
class ApiAgent(private val api: GameApi, @Volatile var policy: Policy, private val log: AgentLog, val stats: Stats) {
    private var lastSeq = -1L
    private var lastHeard = 0L
    private var lastMoveAt = 0L
    private fun quietSince() = System.currentTimeMillis() - lastHeard
    private var actedOnPieces = -1  // the game's piece count when we last sent a move: one move per piece
    private var expected: Rules.State? = null
    // The next move is worked out on a background thread while the game runs. The search can take longer
    // than the gap between pieces on a throttled phone, so a move never waits on it for long (ADR 0009).
    private var ahead: java.util.concurrent.Future<Policy.Choice?>? = null
    private val planner = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "agent-planner").apply { isDaemon = true }
    }

    /** The plan for this piece: at once if ready; at low levels after waiting for it; else after [PLAN_GRACE_MS]. */
    private fun takePlan(level: Int): Policy.Choice? {
        val f = ahead ?: return null
        ahead = null
        return try {
            if (level < QUICK_FROM_LEVEL) f.get()
            else f.get(PLAN_GRACE_MS, java.util.concurrent.TimeUnit.MILLISECONDS)
        } catch (_: java.util.concurrent.TimeoutException) {
            stats.latePlans++
            f.cancel(false)  // not queued behind the next plan: a running search finishes, unused
            null
        }
    }

    private fun dropPlan() { ahead?.cancel(false); ahead = null }

    /** Wait until no plan is running (before closing a model the planner may be using). */
    fun waitForPlanner() {
        try { planner.submit {}.get(5, java.util.concurrent.TimeUnit.SECONDS) } catch (_: Exception) {}
    }

    fun close() {
        planner.shutdown()
        planner.awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS)
    }
    val searchTimes = SearchTimes()
    val answerTimes = AnswerTimes()
    private var answeredType: PieceType? = null  // the piece the last commands moved
    private var answeredTookMs = 0.0             // and how long this agent took to send them
    private var answeredDelivered = -1L          // where the time went before sending: game -> this app,
    private var answeredWaited = -1L             // and received -> this agent started on it
    private var answeredSentAt = 0L               // uptime when sent
    /** The device's shared clock (SystemClock.uptimeMillis on the phone); 0 where there is none (tests). */
    var clock: () -> Long = { 0L }

    /** [Policy.choose] with its time recorded under [kind]. */
    private fun search(p: Policy, state: Rules.State, kind: String): Policy.Choice? {
        val t = System.nanoTime()
        val c = if (kind.startsWith("quick")) p.chooseQuick(state) else p.choose(state)
        val ms = (System.nanoTime() - t) / 1e6
        searchTimes.record(kind, ms, p.lastPlacementsMs, p.lastModelMs)
        if (kind == "now" || kind == "quick") log.info("API: $kind search in ${ms.toLong()} ms (placements ${p.lastPlacementsMs.toLong()}, " +
            "model ${p.lastModelMs.toLong()})")
        return c
    }

    private var lastWhy = ""

    /** One state from the game. False when the game is not in play (or the API is silent). */
    fun step(): Boolean {
        // No news within the wait is normal (a line clear's spawn delay is ~350 ms): stay on the API while the
        // game was last seen in play, and hand over only when it reports another phase or goes silent for long.
        val s = api.await(lastSeq, 250) ?: return api.connected && quietSince().let { it < 3000 }
        lastSeq = s.seq
        lastHeard = System.currentTimeMillis()
        val active = s.active
        // Logged when the phase changes (not between pieces, which alternate every spawn).
        val why = if (s.phase != "PLAYING") "phase ${s.phase}" else "playing"
        if (why != lastWhy) { log.info("API: ${s.mode} seq ${s.seq} pieces ${s.pieces}: $why"); lastWhy = why }
        if (s.phase != "PLAYING" || active == null || s.holdUsed) {
            if (s.phase != "PLAYING") { expected = null; dropPlan() }
            return s.phase == "PLAYING"  // between pieces: keep waiting here
        }
        if (s.pieces == actedOnPieces) return true  // the same piece again (already answered)
        val t0 = System.nanoTime()
        val pickedUpAt = clock()
        val sinceLast = if (lastMoveAt == 0L) 0 else (t0 - lastMoveAt) / 1_000_000
        if (sinceLast > 600) log.info("API: ${sinceLast} ms since the last move (lines ${s.lines})")
        lastMoveAt = t0
        val queue = listOf(active.type) + s.next
        val hud = hudInfo(s)
        // Back-to-back and combo change what a clear is worth: from the game if it sends them, else carried
        // from the last prediction.
        val prior = expected
        val state = Rules.observed(Rules.Config(mode = FreePlayText.rulesMode(hud), queue = ObservedQueue(queue)),
            s.board.copyOf(), active, s.hold,
            backToBack = s.backToBack ?: prior?.backToBack ?: false, combo = s.combo ?: prior?.combo ?: -1,
            zenClears = s.zenClears)
        val planned = if (matches(s)) takePlan(s.level) else { dropPlan(); null }
        val t = s.timing
        val type = answeredType
        val timingNote = if (t != null && type != null && t.answeredY != Int.MIN_VALUE) {
            answerTimes.record(t.frameMs, type.spawnY - t.publishedY, type.spawnY - t.answeredY, t.answerMs, answeredTookMs)
            val back = if (t.answeredAt > 0 && answeredSentAt > 0) t.answeredAt - answeredSentAt else -1
            answerTimes.recordHops(answeredDelivered, answeredWaited, back)
            " (last piece: published ${type.spawnY - t.publishedY} rows down, commands arrived after ${t.answerMs} ms " +
                "(${t.answerTicks} ticks; delivered in $answeredDelivered ms, waited $answeredWaited ms to start, this agent ${answeredTookMs.toLong()} ms, back to the game $back ms) " +
                "at ${type.spawnY - t.answeredY} rows down; frames ${t.frameMs.toLong()} ms)"
        } else ""
        checkPrediction(s, timingNote)
        val replayed = planned?.let { p ->
            Placements.replay(state, p.afterstate.placement)
                ?.let { Policy.Choice(it, p.q, p.candidates) }
        }
        // Off plan: the piece is already falling. At high levels a full search lets it fall too far, so
        // shortlist with the heuristic and ask the model about the few best (ADR 0009).
        val choice = replayed ?: search(policy, state, if (s.level >= QUICK_FROM_LEVEL) "quick" else "now") ?: return true
        if (replayed != null) stats.plannedAhead++
        api.send(s.seq, commands(choice.afterstate.placement.path))
        actedOnPieces = s.pieces
        answeredType = choice.afterstate.placement.piece.type
        answeredTookMs = (System.nanoTime() - t0) / 1e6
        answeredSentAt = clock()
        answeredDelivered = if (s.publishedAt > 0 && s.receivedAt > 0) s.receivedAt - s.publishedAt else -1
        answeredWaited = if (s.receivedAt > 0 && pickedUpAt > 0) pickedUpAt - s.receivedAt else -1
        val took = (System.nanoTime() - t0) / 1_000_000
        stats.decisionMs += took
        if (took >= 100) stats.slowMoves++
        stats.maxMoveMs = maxOf(stats.maxMoveMs, took)
        if (took > 60) log.info("API: slow move, ${took} ms (${if (replayed != null) "planned" else "chosen now"})")
        val a = choice.afterstate
        stats.pieces++
        stats.lines += a.linesCleared
        stats.linesSinceClear += a.linesCleared
        if (a.toppedOut) stats.zenClears++
        expected = a.state
        // Work out the next move on the planner thread while this piece locks and the next one spawns.
        val next = a.state.takeIf { it.active != null && !a.toppedOut }
        val kind = planKind(s.level)
        val p = policy
        val level = s.level
        ahead = next?.let { st ->
            planner.submit(java.util.concurrent.Callable {
                val t1 = System.nanoTime()
                val c = search(p, st, kind)
                val planMs = (System.nanoTime() - t1) / 1e6
                if (kind == "ahead") notePlanTime(planMs, level)
                if (planMs > 250) log.info("API: planning ahead ($kind) took ${planMs.toLong()} ms")
                c
            })
        }
        return true
    }

    // Planning ahead only helps if it finishes before the next piece appears. When the phone throttles, a full
    // search can take 200-300 ms, so at high levels planning switches to the quick search while full searches
    // average over PLAN_BUDGET_MS, and tries a full one again every PLAN_PROBE_EVERY moves (ADR 0009).
    @Volatile private var planAvgMs = 0.0
    @Volatile private var quickPlanning = false
    private var sinceProbe = 0

    /**
     * Set while the phone throttles its CPU. A full plan-ahead search then outlasts the gap between pieces
     * and its threads keep the game's next message waiting for a core (50-70 ms instead of 2 ms on
     * 2026-12-25), so at high levels planning stays on the quick search, with no probes, until it clears.
     */
    @Volatile var throttled = false

    private fun planKind(level: Int): String {
        if (level >= QUICK_FROM_LEVEL && throttled) return "quick ahead"
        if (level < QUICK_FROM_LEVEL || !quickPlanning) return "ahead"
        if (++sinceProbe >= PLAN_PROBE_EVERY) { sinceProbe = 0; return "ahead" }
        return "quick ahead"
    }

    private fun notePlanTime(ms: Double, level: Int) {
        // While planning quick, each full search is a probe and counts on its own.
        planAvgMs = if (planAvgMs == 0.0 || quickPlanning) ms else planAvgMs * 0.5 + ms * 0.5
        if (level < QUICK_FROM_LEVEL) return
        if (!quickPlanning && planAvgMs > PLAN_BUDGET_MS) {
            quickPlanning = true
            log.info("API: full searches average ${planAvgMs.toLong()} ms, so planning ahead with the quick search")
        } else if (quickPlanning && planAvgMs < PLAN_BUDGET_MS * 0.7) {
            quickPlanning = false
            log.info("API: full searches are back to ${planAvgMs.toLong()} ms, so planning ahead with the full search")
        }
    }

    private fun matches(s: ApiState): Boolean {
        val e = expected ?: return false
        val ea = e.active ?: return false
        val sa = s.active ?: return false
        return ea.type == sa.type && ea.rot == sa.rot && ea.x == sa.x && sa.y <= ea.y && e.hold == s.hold &&  // at high levels it has fallen by now
            s.next.firstOrNull() == e.config.queue.at(e.nextIndex) &&
            (0 until 20 * Rules.WIDTH).all { (e.board[it] != 0) == (s.board[it] != 0) }
    }

    private fun checkPrediction(s: ApiState, note: String = "") {
        val e = expected ?: return
        expected = null
        val diff = (0 until 20 * Rules.WIDTH).count { (e.board[it] != 0) != (s.board[it] != 0) }
        if (diff > 0) { stats.mismatchedPieces++; log.warn("API: board differs from prediction in $diff cells$note") }
    }

    companion object {
        /** From this level (or Zen speed) up, an off-plan move uses the quick search (ADR 0009). */
        const val QUICK_FROM_LEVEL = 10
        const val PLAN_BUDGET_MS = 120.0
        const val PLAN_PROBE_EVERY = 20
        const val PLAN_GRACE_MS = 15L

        /** The game's mode as the HUD would name it ("MARATHON" -> Marathon, with its level). */
        fun hudInfo(s: ApiState): HudInfo {
            val name = s.mode.lowercase().replaceFirstChar { it.uppercase() }
            return HudInfo(name, if (s.mode == "MARATHON") s.level else null)
        }

        fun commands(path: String): List<String> = path.map {
            when (it) {
                'H' -> "HOLD"
                'c' -> "ROTATE_CW"
                'w' -> "ROTATE_CCW"
                'L' -> "SHIFT_LEFT"
                'R' -> "SHIFT_RIGHT"
                else -> error("no command for path token $it")
            }
        } + "HARD_DROP"
    }
}
