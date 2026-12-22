package dev.blocknightagent.core

/** What the agent needs from the phone. The app implements it with an AccessibilityService. */
interface Device {
    val gamePackage: String
    fun foregroundPackage(): String?
    fun launchGame()
    fun nodes(): List<Node>
    /** A screenshot, or null if one is not available right now (rate limit, secure window, ...). */
    fun screenshot(): Frame?
    /** Tap and wait until the gesture has been dispatched; false if it was cancelled. */
    fun tap(x: Int, y: Int, durationMs: Long): Boolean
    /** Tap several points in order as one gesture: [tapMs] down, [gapMs] up between taps. False if cancelled. */
    fun tapSequence(points: List<Pair<Int, Int>>, tapMs: Long, gapMs: Long): Boolean {
        for ((x, y) in points) { if (!tap(x, y, tapMs)) return false; sleep(gapMs) }
        return true
    }
    /** True when [screenshot] is a live stream (screen recording): no rate limit, fresh frames every ~16 ms. */
    val liveFrames: Boolean get() = false
    fun sleep(ms: Long)
    fun now(): Long
}

/** Frames this soon after a gesture may predate it (input is read on the next tick, drawn on the one after). */
const val FRAME_SETTLE_MS = 40L

interface AgentLog {
    fun info(msg: String)
    fun warn(msg: String)
}

/** Lifetime counters, written to the stats file. */
data class Stats(
    var games: Int = 0,          // "Run over" sheets (hold block-outs) and fresh games started
    var pieces: Long = 0,
    var lines: Long = 0,         // predicted from each placement
    var zenClears: Long = 0,     // top-outs that Zen absorbed by clearing 10 rows
    var parseFailures: Long = 0,
    var mismatchedPieces: Long = 0, // the board after a placement differed from the prediction
    var recoveries: Long = 0,    // relaunches, resumes, menu navigation
    var unknownScreens: Long = 0,
    var decisionMs: Long = 0,    // total time spent parsing + choosing
    var bestLinesBetweenClears: Long = 0,
    var linesSinceClear: Long = 0,
    var plannedAhead: Long = 0,  // moves worked out before the piece appeared
    var slowMoves: Long = 0,     // API moves that took 100 ms or more to send
    var latePlans: Long = 0,     // API moves whose background plan was not ready in time
    var maxMoveMs: Long = 0,     // the slowest API move since the service last reset it (for the periodic log)
)

/**
 * The state machine (PLAYING / PIECE_LANDING / GAME_OVER / MENU / UNKNOWN). Call [step] in a loop.
 * Pure Kotlin over [Device], so the JVM tests drive it with a simulated phone.
 */
class Agent(
    private val device: Device,
    /** Swappable between pieces (the app switches models without restarting). */
    @Volatile var policy: Policy,
    private val log: AgentLog,
    var calibration: Calibration? = null,
    private val onCalibrated: (Calibration) -> Unit = {},
    val stats: Stats = Stats(),
    private val tapMs: Long = 50,
    private val gapMs: Long = 50,
    /** Tap timing within one batched gesture when frames are live. Game ticks are 16.7 ms. */
    private val fastTapMs: Long = 30,
    private val fastGapMs: Long = 30,
    /** Called once for each finished game, with what its "Run over" sheet showed. */
    private val onGameOver: (GameResult) -> Unit = {},
    /** After a loss: press "Try again" (true), or leave the score card up and wait for the person (false). */
    private val playAgain: () -> Boolean = { true },
) {
    enum class Phase { PLAYING, PIECE_LANDING, GAME_OVER, MENU, PAUSED, AWAY, UNKNOWN, STOPPED }

    var phase = Phase.UNKNOWN
        private set
    private var expected: Rules.State? = null      // predicted state after the last placement
    private var ahead: Policy.Choice? = null        // the move for [expected], worked out while the piece fell
    private var boardBeforeDrop: IntArray? = null   // to spot frames from before the last drop took effect
    private var actedAt = Long.MIN_VALUE / 2
    private var lastKeys = ""            // device.now() when the last gesture finished
    private var backoffMs = 250L
    private var parseRetries = 0
    private var calibrationFailures = 0
    private var buttons: Buttons? = null
    private var leftGame = false                    // the game left the screen since the agent last played
    private var waitingFor: String? = null          // logged once per wait, not on every step
    /** The mode (and Marathon level) last seen in play, from the HUD or the game API. */
    var hud: HudInfo? = null
        private set
    private var resultRecorded = false              // this game's result sheet has been logged
    private var resultTries = 0

    /** The game API is driving play: it knows the mode, which the screen agent then never sees. */
    fun noteMode(info: HudInfo) {
        hud = info
        resultRecorded = false
    }

    /**
     * The game's API reports a game in play (or its countdown). The screen agent's backoff only reset when it
     * played from the screen itself, so with the API driving it kept doubling on every unrecognised screen
     * (a countdown, a menu in transition) until it slept 30 s at a time; a resumed game then went unplayed
     * through that sleep and topped out (the 944-million Marathon, 2026-12-21).
     */
    fun apiInPlay() { backoffMs = 250 }

    /**
     * The longest wait on an unrecognised screen. With the game's API connected the caller lowers it: a game
     * can start or resume at any moment, and a sleep already under way is not cut short when it does.
     */
    @Volatile var maxBackoffMs = 30_000L
        set(v) { field = v; backoffMs = backoffMs.coerceAtMost(v) }

    /** Wait for the person: they left the game, paused it, or went to a menu. */
    private fun waitFor(p: Phase, note: String) {
        phase = p
        expected = null
        if (waitingFor != note) { log.info(note); waitingFor = note }
        device.sleep(1000)
    }

    /**
     * One step. The agent plays only while the game is in front, and it never fights the person for the phone:
     * if they leave the game, pause it, or exit to a menu, it waits until they come back to a running game.
     * The one screen it gets past by itself is "Run over" (Try again), and the pause the game shows after
     * someone switched away and back (Resume).
     */
    fun step() {
        if (phase == Phase.STOPPED) return
        val fg = device.foregroundPackage()
        if (fg != device.gamePackage) {
            leftGame = true
            waitFor(Phase.AWAY, "the game is not in front ($fg); waiting until it is opened again")
            return
        }
        val nodes = device.nodes()
        when (val screen = ScreenClassifier.classify(nodes)) {
            Screen.PLAYING -> {
                leftGame = false; waitingFor = null; resultRecorded = false
                FreePlayText.hud(nodes)?.let { hud = it }
                play(nodes)
            }
            Screen.GAME_OVER -> gameOver(nodes)
            Screen.PAUSED ->
                if (leftGame) { leftGame = false; leave(screen, nodes) }
                else waitFor(Phase.PAUSED, "the game is paused; waiting for Resume")
            Screen.MENU -> waitFor(Phase.MENU, "on a menu; waiting for a game to start")
            Screen.UNKNOWN -> {
                phase = Phase.UNKNOWN
                stats.unknownScreens++
                device.sleep(backoffMs)
                backoffMs = (backoffMs * 2).coerceAtMost(maxBackoffMs)
            }
        }
    }

    /** A lost game: log its result once, then start the next one or wait on the score card. */
    private fun gameOver(nodes: List<Node>) {
        if (!resultRecorded) {
            // Wait up to ~3 s for the whole sheet, then take what it shows.
            val whole = FreePlayText.result(nodes, hud, System.currentTimeMillis(), complete = true)
            if (whole == null && ++resultTries < 10) { device.sleep(300); return }
            resultTries = 0
            resultRecorded = true
            stats.games++
            endEpisode()
            val r = whole ?: FreePlayText.result(nodes, hud, System.currentTimeMillis())
            if (r != null) {
                log.info("game over: ${r.mode}, score ${r.score}, lines ${r.lines}, pieces ${r.pieces}" +
                    (r.level?.let { ", level $it" } ?: ""))
                onGameOver(r)
            } else {
                log.warn("game over, but no score on the sheet: ${nodes.map { it.text }}")
            }
        }
        if (playAgain()) leave(Screen.GAME_OVER, nodes)
        else waitFor(Phase.GAME_OVER, "game over; leaving the score card up until a new game starts")
    }

    private fun leave(screen: Screen, nodes: List<Node>) {
        phase = if (screen == Screen.GAME_OVER) Phase.GAME_OVER else Phase.MENU
        val target = ScreenClassifier.exitTarget(screen, nodes)
        if (target == null) {
            log.warn("$screen with nothing to press: ${nodes.map { it.text }}")
            device.sleep(backoffMs)
            backoffMs = (backoffMs * 2).coerceAtMost(maxBackoffMs)
            return
        }
        log.info("$screen: pressing '${target.text}'")
        stats.recoveries++
        device.tap(target.cx, target.cy, tapMs)
        expected = null
        device.sleep(3500)  // the 3-2-1 countdown
    }

    private fun endEpisode() {
        stats.bestLinesBetweenClears = maxOf(stats.bestLinesBetweenClears, stats.linesSinceClear)
        stats.linesSinceClear = 0
    }

    private fun play(nodes: List<Node>) {
        backoffMs = 250
        val frame = device.screenshot() ?: run { device.sleep(100); return }
        val t0 = device.now()
        val cal = calibration ?: Calibration.detect(frame)?.also {
            calibration = it
            onCalibrated(it)
            log.info("calibrated: $it")
        }
        if (cal == null) {
            calibrationFailures++
            if (calibrationFailures >= 20) {
                log.warn("calibration failed $calibrationFailures times; stopping. Start a new game and restart the agent.")
                phase = Phase.STOPPED
            } else {
                device.sleep(500)
            }
            return
        }
        if (!cal.frameMatches(frame)) {
            if (phase != Phase.UNKNOWN) log.warn("the well is not where calibration put it; waiting")
            phase = Phase.UNKNOWN
            device.sleep(200)
            return
        }
        if (buttons == null) buttons = Buttons.fromNodes(nodes, frame.width, frame.height)

        // A frame from before the last drop took effect shows the old piece again: skip it.
        // After a second with no change, stop waiting for one (a missed drop leaves the screen as it was).
        val waited = device.now() - actedAt > 1000
        if (!waited && frame.timeMs != Long.MIN_VALUE && frame.timeMs < actedAt + FRAME_SETTLE_MS) { device.sleep(4); return }
        val obs = BoardParser.parse(frame, cal, expected?.active?.type)
        val before = boardBeforeDrop
        if (before != null && !waited) {
            if (obs.board.contentEquals(before)) { device.sleep(4); return }
            boardBeforeDrop = null
        }
        val queue = obs.queue()
        if (obs.active == null || queue == null || obs.unknownCells > 0) {
            // Between pieces (ARE), the countdown digit, or an animation: look again shortly.
            parseRetries++
            val limit = if (device.liveFrames) 60 else 10
            if (parseRetries == limit) {
                stats.parseFailures++
                log.warn("no parse after $parseRetries tries: active=${obs.active} next=${obs.next} unknown=${obs.unknownCells}")
                expected = null
                ahead = null
            }
            device.sleep(if (parseRetries < limit) (if (device.liveFrames) 8 else 60) else 500)
            return
        }
        parseRetries = 0
        val planned = ahead.takeIf { matchesPrediction(obs) }
        ahead = null
        // The screen does not show back-to-back or the combo: carry them from the last prediction.
        val prior = expected
        checkPrediction(obs)

        val state = Rules.observed(Rules.Config(mode = FreePlayText.rulesMode(hud), queue = ObservedQueue(queue)),
            obs.board, obs.active, obs.hold,
            backToBack = prior?.backToBack ?: false, combo = prior?.combo ?: -1)
        // A move planned ahead was scored on the same board, piece, hold and next piece. Replay it on the
        // observed state so the result carries the queue as seen now (one more preview than the plan had).
        val replayed = planned?.let { p ->
            Placements.replay(state, p.afterstate.placement)
                ?.let { Policy.Choice(it, p.q, p.candidates) }
        }
        val choice = replayed ?: policy.choose(state) ?: run { device.sleep(200); return }
        if (replayed != null) stats.plannedAhead++
        stats.decisionMs += device.now() - t0
        val keys = GesturePlanner.keys(choice.afterstate.placement.path)

        // Confirm the game is still in front right before acting: a late Drop tap on the result sheet would
        // press "Free play" (rules-spec §13). A hold can end the run (block-out), so it goes on its own first.
        if (ScreenClassifier.classify(device.nodes()) != Screen.PLAYING) return
        phase = Phase.PIECE_LANDING
        val b = buttons!!
        val batches = if (keys.first() == Key.HOLD && keys.size > 1) listOf(keys.take(1), keys.drop(1)) else listOf(keys)
        val boardNow = obs.board.copyOf()
        for ((i, batch) in batches.withIndex()) {
            if (i > 0 && ScreenClassifier.classify(device.nodes()) != Screen.PLAYING) return
            // One tap per gesture: multi-stroke gestures lost taps on the S22.
            val (down, up) = if (device.liveFrames) fastTapMs to fastGapMs else tapMs to gapMs
            val ok = batch.all { k -> val (x, y) = b[k]; device.tap(x, y, down).also { device.sleep(up) } }
            if (!ok) {
                log.warn("taps $batch cancelled")
                expected = null
                return
            }
        }
        actedAt = device.now()
        lastKeys = keys.joinToString("") { it.name.take(2) }
        val a = choice.afterstate
        stats.pieces++
        stats.lines += a.linesCleared
        stats.linesSinceClear += a.linesCleared
        if (a.toppedOut) {
            stats.zenClears++
            endEpisode()
        }
        expected = a.state
        boardBeforeDrop = boardNow
        phase = Phase.PLAYING
        if (device.liveFrames) {
            // Work out the next move during the spawn delay; it is used if the next frame matches the prediction.
            ahead = a.state.takeIf { it.active != null && !a.toppedOut }?.let { policy.choose(it) }
        } else {
            device.sleep(if (a.linesCleared > 0) 400 else 150)  // ARE: 6 ticks, +15 with a line clear
        }
    }

    /** The frame shows exactly the predicted board, piece, hold and next piece. */
    private fun matchesPrediction(obs: Observation): Boolean {
        val e = expected ?: return false
        val act = obs.active ?: return false
        val ea = e.active ?: return false
        if (act.type != ea.type || act.rot != ea.rot || act.x != ea.x || act.y > ea.y) return false  // it may have fallen any distance
        if (obs.hold != e.hold) return false
        if (obs.next.firstOrNull() != e.config.queue.at(e.nextIndex)) return false
        for (i in 0 until 20 * Rules.WIDTH) if ((e.board[i] != 0) != (obs.board[i] != 0)) return false
        return true
    }

    /** Compare what we see with what we predicted after the last placement (input or parse errors). */
    private fun checkPrediction(obs: Observation) {
        val e = expected ?: return
        expected = null
        var diff = 0
        for (i in 0 until 20 * Rules.WIDTH) if ((e.board[i] != 0) != (obs.board[i] != 0)) diff++
        if (diff > 0) {
            stats.mismatchedPieces++
            log.warn("board differs from prediction in $diff cells (after keys $lastKeys)")
        }
    }
}
