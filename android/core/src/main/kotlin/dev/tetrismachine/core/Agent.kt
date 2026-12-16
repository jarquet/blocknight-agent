package dev.tetrismachine.core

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
    fun sleep(ms: Long)
    fun now(): Long
}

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
)

/**
 * The state machine (PLAYING / PIECE_LANDING / GAME_OVER / MENU / UNKNOWN). Call [step] in a loop.
 * Pure Kotlin over [Device], so the JVM tests drive it with a simulated phone.
 */
class Agent(
    private val device: Device,
    private val policy: Policy,
    private val log: AgentLog,
    var calibration: Calibration? = null,
    private val onCalibrated: (Calibration) -> Unit = {},
    val stats: Stats = Stats(),
    private val tapMs: Long = 50,
    private val gapMs: Long = 50,
) {
    enum class Phase { PLAYING, PIECE_LANDING, GAME_OVER, MENU, PAUSED, AWAY, UNKNOWN, STOPPED }

    var phase = Phase.UNKNOWN
        private set
    private var expected: Rules.State? = null      // predicted state after the last placement
    private var backoffMs = 250L
    private var parseRetries = 0
    private var calibrationFailures = 0
    private var buttons: Buttons? = null
    private var leftGame = false                    // the game left the screen since the agent last played
    private var waitingFor: String? = null          // logged once per wait, not on every step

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
            Screen.PLAYING -> { leftGame = false; waitingFor = null; play(nodes) }
            Screen.GAME_OVER -> leave(screen, nodes)
            Screen.PAUSED ->
                if (leftGame) { leftGame = false; leave(screen, nodes) }
                else waitFor(Phase.PAUSED, "the game is paused; waiting for Resume")
            Screen.MENU -> waitFor(Phase.MENU, "on a menu; waiting for a Zen game to start")
            Screen.UNKNOWN -> {
                phase = Phase.UNKNOWN
                stats.unknownScreens++
                device.sleep(backoffMs)
                backoffMs = (backoffMs * 2).coerceAtMost(30_000)
            }
        }
    }

    private fun leave(screen: Screen, nodes: List<Node>) {
        phase = if (screen == Screen.GAME_OVER) Phase.GAME_OVER else Phase.MENU
        val target = ScreenClassifier.exitTarget(screen, nodes)
        if (target == null) {
            log.warn("$screen with nothing to press: ${nodes.map { it.text }}")
            device.sleep(backoffMs)
            backoffMs = (backoffMs * 2).coerceAtMost(30_000)
            return
        }
        log.info("$screen: pressing '${target.text}'")
        if (screen == Screen.GAME_OVER) {
            stats.games++
            endEpisode()
        }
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
                log.warn("calibration failed $calibrationFailures times; stopping. Start a new Zen game and restart the agent.")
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

        val obs = BoardParser.parse(frame, cal, expected?.active?.type)
        val queue = obs.queue()
        if (obs.active == null || queue == null || obs.unknownCells > 0) {
            // Between pieces (ARE), the countdown digit, or an animation: look again shortly.
            parseRetries++
            if (parseRetries == 10) {
                stats.parseFailures++
                log.warn("no parse after $parseRetries tries: active=${obs.active} next=${obs.next} unknown=${obs.unknownCells}")
                expected = null
            }
            device.sleep(if (parseRetries < 10) 60 else 500)
            return
        }
        parseRetries = 0
        checkPrediction(obs)

        val state = Rules.observed(Rules.Config(queue = ObservedQueue(queue)), obs.board, obs.active, obs.hold)
        val choice = policy.choose(state) ?: run { device.sleep(200); return }
        stats.decisionMs += device.now() - t0
        val keys = GesturePlanner.keys(choice.afterstate.placement.path)

        // Confirm the game is still in front right before acting: a late Drop tap on the result sheet would
        // press "Free play" (rules-spec §13).
        if (ScreenClassifier.classify(device.nodes()) != Screen.PLAYING) return
        phase = Phase.PIECE_LANDING
        val b = buttons!!
        for ((i, k) in keys.withIndex()) {
            if (k == Key.DROP && i > 0 && ScreenClassifier.classify(device.nodes()) != Screen.PLAYING) return
            val (x, y) = b[k]
            if (!device.tap(x, y, tapMs)) {
                log.warn("tap $k cancelled")
                expected = null
                return
            }
            device.sleep(gapMs)
        }
        val a = choice.afterstate
        stats.pieces++
        stats.lines += a.linesCleared
        stats.linesSinceClear += a.linesCleared
        if (a.toppedOut) {
            stats.zenClears++
            endEpisode()
        }
        expected = a.state
        phase = Phase.PLAYING
        device.sleep(if (a.linesCleared > 0) 400 else 150)  // ARE: 6 ticks, +15 with a line clear
    }

    /** Compare what we see with what we predicted after the last placement (input or parse errors). */
    private fun checkPrediction(obs: Observation) {
        val e = expected ?: return
        expected = null
        var diff = 0
        for (i in 0 until 20 * Rules.WIDTH) if ((e.board[i] != 0) != (obs.board[i] != 0)) diff++
        if (diff > 0) {
            stats.mismatchedPieces++
            log.warn("board differs from prediction in $diff cells")
        }
    }
}
