package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import java.io.File
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * A simulated phone: the Kotlin engine drawn into S22-like frames (the palette and geometry measured from the
 * goldens), pad buttons as accessibility nodes, and taps mapped back to engine commands. Exercises the whole
 * loop: calibration, parsing, policy, gesture planning, and recovery.
 */
class FakePhone(seed: Long, private val dropTapChance: Double = 0.0, override val liveFrames: Boolean = false) : Device {
    override val gamePackage = "pt.tiago.blocknight"
    var foreground: String? = gamePackage
    var time = 0L
    val rng = Random(seed)
    var gameSeed = seed
    var state: Rules.State = newGame()
    var gameOverShowing = false
    var pausedShowing = false
    var leftGame = false
    var blank = false  // a screen the agent cannot classify (a countdown, a menu in transition)
    var taps = 0
    var hudText: String? = null  // the free-play HUD line, e.g. "Lines 12 · level 2"

    private val keyBounds = mapOf(
        Key.LEFT to Node("←", 20, 1868, 212, 2008), Key.RIGHT to Node("→", 232, 1868, 424, 2008),
        Key.SOFT_DROP to Node("↓", 445, 1868, 636, 2008), Key.CCW to Node("⟲", 657, 1868, 848, 2008),
        Key.CW to Node("⟳", 869, 1868, 1060, 2008), Key.HOLD to Node("Hold", 20, 2030, 426, 2170),
        Key.DROP to Node("⤓ Drop", 448, 2030, 1060, 2170),
    )
    private val tryAgain = Node("Try again", 20, 1830, 1060, 1995)
    private val freePlay = Node("Free play", 20, 2030, 1060, 2170)
    private val resume = Node("Resume", 20, 1300, 1060, 1400)

    fun newGame(): Rules.State = Rules.newGame(Rules.Config(queue = BagQueue(gameSeed++)))

    override fun foregroundPackage() = foreground
    override fun launchGame() { foreground = gamePackage }
    override fun sleep(ms: Long) { time += ms }
    override fun now() = time

    override fun nodes(): List<Node> = when {
        foreground != gamePackage || blank -> emptyList()
        gameOverShowing -> listOf(Node("Run over", 300, 1400, 780, 1480),
            Node("Score: ${state.score}", 60, 1500, 1020, 1550), Node("Lines: ${state.lines}", 60, 1560, 1020, 1610),
            Node("Pieces used: ${state.pieces}", 60, 1620, 1020, 1670), tryAgain, freePlay)
        pausedShowing -> listOf(Node("Paused", 18, 111, 162, 255), resume, Node("Restart", 20, 1500, 1060, 1600))
        else -> listOf(Node("Zen", 470, 130, 560, 190)) + listOfNotNull(hudText?.let { Node(it, 300, 1700, 780, 1740) }) +
            keyBounds.values
    }

    override fun tap(x: Int, y: Int, durationMs: Long): Boolean {
        taps++
        if (pausedShowing) {
            if (y in resume.top..resume.bottom) pausedShowing = false
            return true
        }
        if (gameOverShowing) {
            if (y in tryAgain.top..tryAgain.bottom) { gameOverShowing = false; state = newGame() }
            if (y in freePlay.top..freePlay.bottom) { leftGame = true; foreground = "launcher" }
            return true
        }
        val key = keyBounds.entries.firstOrNull { (_, n) -> x in n.left..n.right && y in n.top..n.bottom }?.key ?: return true
        if (dropTapChance > 0 && key != Key.DROP && rng.nextDouble() < dropTapChance) return true  // a missed input
        val s = state
        state = when (key) {
            Key.LEFT -> Rules.shiftStep(s, -1) ?: s
            Key.RIGHT -> Rules.shiftStep(s, 1) ?: s
            Key.CW -> Rules.rotateStep(s, 1) ?: s
            Key.CCW -> Rules.rotateStep(s, -1) ?: s
            Key.HOLD -> Rules.holdNow(s) ?: s
            Key.DROP -> Rules.lockAndSpawn(Rules.hardDrop(s))
            Key.SOFT_DROP -> s
        }
        if (state.outcome != Rules.OUTCOME_PLAYING) gameOverShowing = true
        return true
    }

    override fun screenshot(): Frame? {
        if (foreground != gamePackage) return null
        val w = 1080; val h = 2340
        val px = IntArray(w * h) { rgb(26, 27, 38) }
        fun fill(x0: Int, y0: Int, x1: Int, y1: Int, c: Int) {
            for (y in y0 until y1) for (x in x0 until x1) px[y * w + x] = c
        }
        val frame = rgb(65, 72, 104)
        fill(76, 356, 79, 1840, frame); fill(76, 356, 829, 359, frame)
        fill(87, 367, 90, 1830, frame); fill(87, 367, 822, 370, frame)
        fill(819, 367, 822, 1830, frame); fill(87, 1830, 822, 1833, frame)
        fill(90, 370, 819, 1830, rgb(25, 26, 37))
        fun cell(col: Int, row: Int, t: PieceType) {
            val x0 = 89 + 73 * col; val y0 = 370 + 73 * row
            fill(x0 + 3, y0 + 3, x0 + 70, y0 + 70, color(t))
        }
        val s = state
        for (y in 0 until 20) for (x in 0 until 10) s.board[y * 10 + x].takeIf { it != 0 }?.let { cell(x, 19 - y, PieceType.ofCode(it)) }
        s.active?.cells()?.forEach { if (it[1] in 0 until 20) cell(it[0], 19 - it[1], s.active!!.type) }
        fun mini(t: PieceType?, x0: Int, y0: Int, size: Int) {
            if (t == null) return
            // Like the game, draw the piece's own bounding box (rotation 0 of I, S, Z, T, J, L sits in its top rows).
            val top = t.cells(0).maxOf { it[1] }; val left = t.cells(0).minOf { it[0] }
            t.cells(0).forEach { c ->
                val cx = c[0] - left; val cy = top - c[1]
                fill(x0 + cx * size, y0 + cy * size, x0 + (cx + 1) * size - 2, y0 + (cy + 1) * size - 2, color(t))
            }
        }
        mini(s.hold, 862, 440, 31)
        val q = s.config.queue
        mini(q.at(s.nextIndex), 862, 620, 31)
        mini(q.at(s.nextIndex + 1), 870, 720, 27)
        mini(q.at(s.nextIndex + 2), 870, 800, 27)
        return Frame(w, h, px, if (liveFrames) time else Long.MIN_VALUE)
    }

    companion object {
        fun rgb(r: Int, g: Int, b: Int) = (0xff shl 24) or (r shl 16) or (g shl 8) or b
        fun color(t: PieceType) = Palette.PIECES.getValue(t).let { rgb(it[0], it[1], it[2]) }
    }
}

class AgentTest {
    private val model = OnnxValueModel(File(ROOT, "export/value_v1.onnx").readBytes(), threads = 1)
    private val log = object : AgentLog {
        val warnings = mutableListOf<String>()
        override fun info(msg: String) {}
        override fun warn(msg: String) { warnings += msg }
    }

    @AfterTest
    fun close() = model.close()

    @Test
    fun apiPlayResetsTheScreenBackoff() {
        val phone = FakePhone(seed = 5).apply { blank = true }
        val agent = Agent(phone, Policy(model), log)
        repeat(12) { agent.step() }  // unclassifiable screens: the backoff doubles to its 30 s cap
        var t = phone.time
        agent.step()
        assertEquals(30_000, phone.time - t, "capped backoff")
        agent.apiInPlay()
        t = phone.time
        agent.step()
        assertEquals(250, phone.time - t, "back to the short wait once the API reports a game in play")
        agent.maxBackoffMs = 1000
        repeat(12) { agent.step() }
        t = phone.time
        agent.step()
        assertEquals(1000, phone.time - t, "with the API connected, an unknown screen is looked at again within a second")
    }

    @Test
    fun playsCleanly() {
        val phone = FakePhone(seed = 1)
        val agent = Agent(phone, Policy(model), log)
        var steps = 0
        while (agent.stats.pieces < 300 && steps++ < 5000) agent.step()
        val s = agent.stats
        println("clean: $s, warnings=${log.warnings.take(5)}")
        assertEquals(300, s.pieces)
        assertTrue(s.lines >= 100, "lines ${s.lines}")
        assertEquals(0, s.mismatchedPieces)
        assertEquals(0, s.parseFailures)
        assertEquals(s.lines.toInt(), phone.state.lines, "predicted lines = the game's own count")
        assertTrue(!phone.leftGame)
    }

    @Test
    fun liveFramesPlanAheadAndMakeTheSameMoves() {
        fun run(live: Boolean): Pair<FakePhone, Stats> {
            val phone = FakePhone(seed = 1, liveFrames = live)
            val agent = Agent(phone, Policy(model), log)
            var steps = 0
            while (agent.stats.pieces < 300 && steps++ < 20000) agent.step()
            return phone to agent.stats
        }
        val (slowPhone, slow) = run(false)
        val (fastPhone, fast) = run(true)
        println("live frames: $fast; simulated time ${fastPhone.time} ms vs ${slowPhone.time} ms")
        assertEquals(300, fast.pieces)
        assertEquals(0, fast.mismatchedPieces)
        assertTrue(fast.plannedAhead >= 290, "planned ahead ${fast.plannedAhead}")
        // Planning ahead must not change any decision: the same seed gives the same game.
        assertTrue(slowPhone.state.board.contentEquals(fastPhone.state.board))
        assertEquals(slow.lines, fast.lines)
        assertTrue(fastPhone.time < slowPhone.time / 2, "batched taps and no screenshot waits")
    }

    @Test
    fun survivesMissedInputs() {
        val phone = FakePhone(seed = 2, dropTapChance = 0.05)
        val agent = Agent(phone, Policy(model), log)
        var steps = 0
        while (agent.stats.pieces < 300 && steps++ < 5000) agent.step()
        println("5% missed taps: ${agent.stats}")
        assertEquals(300, agent.stats.pieces)
        assertTrue(agent.stats.mismatchedPieces > 0, "missed taps should show up as mismatches")
        assertTrue(!phone.leftGame)
    }

    @Test
    fun recoversFromGameOverButNeverFightsThePerson() {
        val phone = FakePhone(seed = 3)
        phone.gameOverShowing = true
        val agent = Agent(phone, Policy(model), log)
        agent.step()
        assertTrue(!phone.gameOverShowing, "pressed Try again")
        assertEquals(1, agent.stats.games)
        repeat(20) { agent.step() }

        // The person leaves the game: the agent waits instead of bringing it back.
        phone.foreground = "launcher"
        repeat(5) { agent.step() }
        assertEquals("launcher", phone.foreground, "did not relaunch the game")
        assertEquals(Agent.Phase.AWAY, agent.phase)

        // They come back; the game paused itself while away, so the agent resumes it and plays on.
        phone.foreground = phone.gamePackage
        phone.pausedShowing = true
        agent.step()
        assertTrue(!phone.pausedShowing, "pressed Resume")
        val before = agent.stats.pieces
        repeat(20) { agent.step() }
        assertTrue(agent.stats.pieces > before)

        // They pause it themselves: the agent leaves it paused.
        phone.pausedShowing = true
        val taps = phone.taps
        repeat(5) { agent.step() }
        assertTrue(phone.pausedShowing, "left the person's pause alone")
        assertEquals(taps, phone.taps)
        assertEquals(Agent.Phase.PAUSED, agent.phase)
    }

    @Test
    fun marathonLossIsLoggedAndTheScoreCardStaysUp() {
        val phone = FakePhone(seed = 4)
        phone.hudText = "Lines 0 · level 3"
        val results = mutableListOf<GameResult>()
        val agent = Agent(phone, Policy(model), log, onGameOver = { results += it }, playAgain = { false })
        var steps = 0
        while (agent.stats.pieces < 30 && steps++ < 2000) agent.step()
        assertEquals("Marathon", agent.hud?.mode)

        phone.gameOverShowing = true
        val taps = phone.taps
        repeat(5) { agent.step() }
        assertEquals(1, results.size, "logged once")
        val r = results.single()
        assertEquals("Marathon", r.mode)
        assertEquals(3, r.level)
        assertEquals(phone.state.score, r.score)
        assertEquals(phone.state.lines, r.lines)
        assertEquals(phone.state.pieces, r.pieces)
        assertTrue(phone.gameOverShowing, "left the score card up")
        assertEquals(taps, phone.taps)
        assertEquals(Agent.Phase.GAME_OVER, agent.phase)
        assertEquals(1, agent.stats.games)

        // The person starts the next game: the agent plays it and logs its result too.
        phone.gameOverShowing = false
        phone.state = phone.newGame()
        val before = agent.stats.pieces
        repeat(30) { agent.step() }
        assertTrue(agent.stats.pieces > before)
        phone.gameOverShowing = true
        agent.step()
        assertEquals(2, results.size)
    }

    @Test
    fun freePlayTextAndHighScores() {
        fun n(t: String) = Node(t, 0, 0, 1, 1)
        assertEquals(HudInfo("Marathon", 7), FreePlayText.hud(listOf(n("Hold"), n("Lines 64 · level 7"))))
        assertEquals(HudInfo("Zen", null), FreePlayText.hud(listOf(n("Pieces 120"))))
        assertEquals(HudInfo("Ultra", null), FreePlayText.hud(listOf(n("Score 1,200 · lines 9"))))
        assertEquals(HudInfo("Sprint", null), FreePlayText.hud(listOf(n("12 lines to go"))))
        assertEquals(null, FreePlayText.hud(listOf(n("Hold"))))
        val r = FreePlayText.result(listOf(n("Run over"), n("Score: 123456"), n("Lines: 150"), n("Pieces used: 400")),
            HudInfo("Marathon", 15), 5)!!
        assertEquals(GameResult("Marathon", 123456, 150, 400, 15, 5), r)
        assertEquals(null, FreePlayText.result(listOf(n("Run over")), null, 0))
        assertEquals(null, FreePlayText.result(listOf(n("Score: 5")), null, 0, complete = true), "lines and pieces not shown yet")

        var list = emptyList<GameResult>()
        for (i in 1..12) list = HighScores.add(list, GameResult("Marathon", (i * 37 % 13).toLong(), i, i, 1, i.toLong()))
        assertEquals(10, list.size)
        assertEquals(list.sortedByDescending { it.score }.map { it.score }, list.map { it.score })
        assertEquals(12L, list.first().score)

        // The same score card read again later (Run turned off and on in front of it) is not a new game.
        val again = list.first().copy(mode = "Unknown", endedAtMs = 99)
        assertEquals(list, HighScores.add(list, again))
    }

    /** The uiautomator dump from the S22 while playing (testdata/screens/zen_playing_ui.xml). */
    private fun deviceNodes(): List<Node> {
        val xml = File(ROOT, "testdata/screens/zen_playing_ui.xml").readText()
        return Regex("<node ([^>]*)>").findAll(xml).mapNotNull { m ->
            val a = Regex("(\\S+)=\"([^\"]*)\"").findAll(m.groupValues[1]).associate { it.groupValues[1] to it.groupValues[2] }
            val text = a["text"].takeUnless { it.isNullOrEmpty() } ?: a["content-desc"].takeUnless { it.isNullOrEmpty() }
            val b = Regex("\\d+").findAll(a["bounds"] ?: "").map { it.value.toInt() }.toList()
            if (text == null || b.size != 4) null else Node(text, b[0], b[1], b[2], b[3])
        }.toList()
    }

    @Test
    fun deviceTreeIsPlayingAndButtonsAreThePad() {
        val nodes = deviceNodes()
        assertTrue(nodes.any { it.text == "Paused" }, "the pause button's label")
        assertEquals(Screen.PLAYING, ScreenClassifier.classify(nodes))
        val b = Buttons.fromNodes(nodes, 1080, 2340)
        assertEquals(223 to 2100, b[Key.HOLD])      // the Hold key, not the hold box beside the well
        assertEquals(754 to 2100, b[Key.DROP])
        assertEquals(115 to 1938, b[Key.LEFT])
        assertEquals(965 to 1938, b[Key.CW])
    }

    @Test
    fun keysForPaths() {
        assertEquals(listOf(Key.HOLD, Key.CW, Key.CW, Key.LEFT, Key.DROP), GesturePlanner.keys("HccL"))
        assertEquals(listOf(Key.DROP), GesturePlanner.keys(""))
        assertEquals(listOf(Key.CCW, Key.RIGHT, Key.RIGHT, Key.DROP), GesturePlanner.keys("wRR"))
    }

    @Test
    fun screenClassifier() {
        val pad = listOf(Node("Hold", 0, 0, 1, 1), Node("⤓ Drop", 0, 0, 1, 1), Node("Zen", 0, 0, 1, 1))
        assertEquals(Screen.PLAYING, ScreenClassifier.classify(pad))
        assertEquals(Screen.GAME_OVER, ScreenClassifier.classify(listOf(Node("Run over", 0, 0, 1, 1), Node("Free play", 0, 0, 1, 1))))
        assertEquals(Screen.PAUSED, ScreenClassifier.classify(pad + listOf(Node("Paused", 0, 0, 1, 1), Node("Resume", 0, 0, 1, 1), Node("Restart", 0, 0, 1, 1))))
        assertEquals(Screen.PLAYING, ScreenClassifier.classify(pad + Node("Paused", 0, 0, 1, 1)))
        assertEquals(Screen.MENU, ScreenClassifier.classify(listOf(Node("Free play · Resume Zen", 0, 0, 1, 1))))
        assertEquals(Screen.UNKNOWN, ScreenClassifier.classify(emptyList()))
        assertEquals("Try again", ScreenClassifier.exitTarget(Screen.GAME_OVER,
            listOf(Node("Free play", 0, 0, 1, 1), Node("Try again", 0, 0, 1, 1)))?.text)
    }
}
