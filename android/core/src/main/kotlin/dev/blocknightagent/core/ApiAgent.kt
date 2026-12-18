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
)

/** The modded game's API: wait for a newer state, send commands (by Block Night's Command names). */
interface GameApi {
    val connected: Boolean
    fun await(afterSeq: Long, timeoutMs: Long): ApiState?
    fun send(seq: Long, commands: List<String>)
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
    private var ahead: Policy.Choice? = null
    val searchTimes = SearchTimes()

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

    /** One state from the game. False when the game is not in play (or the API is silent). */
    fun step(): Boolean {
        // No news within the wait is normal (a line clear's spawn delay is ~350 ms): stay on the API while the
        // game was last seen in play, and hand over only when it reports another phase or goes silent for long.
        val s = api.await(lastSeq, 250) ?: return api.connected && quietSince().let { it < 3000 }
        lastSeq = s.seq
        lastHeard = System.currentTimeMillis()
        val active = s.active
        if (s.phase != "PLAYING" || active == null || s.holdUsed) {
            if (s.phase != "PLAYING") { expected = null; ahead = null }
            return s.phase == "PLAYING"  // between pieces: keep waiting here
        }
        if (s.pieces == actedOnPieces) return true  // the same piece again (already answered)
        val t0 = System.nanoTime()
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
            backToBack = s.backToBack ?: prior?.backToBack ?: false, combo = s.combo ?: prior?.combo ?: -1)
        val planned = ahead.takeIf { matches(s) }
        checkPrediction(s)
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
        // Work out the next move while the game runs its spawn delay.
        val t1 = System.nanoTime()
        val kind = planKind(s.level)
        ahead = a.state.takeIf { it.active != null && !a.toppedOut }?.let { search(policy, it, kind) }
        val planMs = (System.nanoTime() - t1) / 1e6
        if (kind == "ahead") notePlanTime(planMs, s.level)
        if (planMs > 250) log.info("API: planning ahead ($kind) took ${planMs.toLong()} ms")
        return true
    }

    // Planning ahead only helps if it finishes before the next piece appears. When the phone throttles, a full
    // search can take 200-300 ms, so at high levels planning switches to the quick search while full searches
    // average over PLAN_BUDGET_MS, and tries a full one again every PLAN_PROBE_EVERY moves (ADR 0009).
    private var planAvgMs = 0.0
    private var quickPlanning = false
    private var sinceProbe = 0

    private fun planKind(level: Int): String {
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

    private fun checkPrediction(s: ApiState) {
        val e = expected ?: return
        expected = null
        val diff = (0 until 20 * Rules.WIDTH).count { (e.board[it] != 0) != (s.board[it] != 0) }
        if (diff > 0) { stats.mismatchedPieces++; log.warn("API: board differs from prediction in $diff cells") }
    }

    companion object {
        /** From this level (or Zen speed) up, an off-plan move uses the quick search (ADR 0009). */
        const val QUICK_FROM_LEVEL = 10
        const val PLAN_BUDGET_MS = 120.0
        const val PLAN_PROBE_EVERY = 20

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
