package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import java.io.File
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The game API simulated with the rules engine: a state per spawn, commands applied in one tick. */
class FakeApi(seed: Long, private val dropChance: Double = 0.0, private val level: Int = 1) : GameApi {
    var state: Rules.State = Rules.newGame(Rules.Config(queue = BagQueue(seed)))
    private var seq = 0L
    private var published = -1L
    private val rng = java.util.Random(seed)
    override val connected = true

    override fun await(afterSeq: Long, timeoutMs: Long): ApiState? {
        if (published <= afterSeq) { published = ++seq }
        val s = state
        val q = s.config.queue
        return ApiState(published, if (s.outcome == Rules.OUTCOME_PLAYING) "PLAYING" else "RESULT", "ZEN", level, s.board.copyOf(),
            s.active, s.hold, s.holdUsed, (0..2).map { q.at(s.nextIndex + it)!! }, s.nextIndex, s.lines)
    }

    override fun send(seq: Long, commands: List<String>) {
        var s = state
        for (c in commands) {
            if (c != "HARD_DROP" && dropChance > 0 && rng.nextDouble() < dropChance) continue
            s = when (c) {
                "SHIFT_LEFT" -> Rules.shiftStep(s, -1) ?: s
                "SHIFT_RIGHT" -> Rules.shiftStep(s, 1) ?: s
                "ROTATE_CW" -> Rules.rotateStep(s, 1) ?: s
                "ROTATE_CCW" -> Rules.rotateStep(s, -1) ?: s
                "HOLD" -> Rules.holdNow(s) ?: s
                "HARD_DROP" -> Rules.lockAndSpawn(Rules.hardDrop(s))
                else -> error(c)
            }
        }
        state = s
    }
}

class ApiAgentTest {
    private val model = OnnxValueModel(File(ROOT, "export/value_v1.onnx").readBytes(), threads = 1)
    private val log = object : AgentLog {
        val warnings = mutableListOf<String>()
        val infos = mutableListOf<String>()
        override fun info(msg: String) { infos += msg }
        override fun warn(msg: String) { warnings += msg }
    }

    private val agents = mutableListOf<ApiAgent>()
    private fun agent(api: FakeApi, policy: Policy) = ApiAgent(api, policy, log, Stats()).also { agents += it }

    @AfterTest
    fun close() {
        agents.forEach { it.close() }  // the planner thread may still be using the model
        model.close()
    }

    @Test
    fun playsThroughTheApiWithTheSameMovesAsTheScreenAgent() {
        val api = FakeApi(seed = 1)  // the same game as AgentTest.playsCleanly (FakePhone seed 1)
        val agent = agent(api, Policy(model))
        repeat(300) { agent.step() }
        println("API: ${agent.stats}")
        assertEquals(300, agent.stats.pieces)
        assertEquals(0, agent.stats.mismatchedPieces)
        assertTrue(agent.stats.plannedAhead >= 290)
        assertEquals(118, agent.stats.lines)
        assertEquals(118, api.state.lines)
    }

    @Test
    fun noticesLostCommands() {
        val api = FakeApi(seed = 2, dropChance = 0.05)
        val agent = agent(api, Policy(model))
        repeat(300) { agent.step() }
        assertEquals(300, agent.stats.pieces)
        assertTrue(agent.stats.mismatchedPieces > 0)
    }

    @Test
    fun offPlanMovesUseTheQuickSearchAtHighLevels() {
        for ((level, kind) in listOf(1 to "now", ApiAgent.QUICK_FROM_LEVEL to "quick")) {
            log.infos.clear()
            val api = FakeApi(seed = 2, dropChance = 0.05, level = level)
            val agent = agent(api, Policy(model))
            repeat(200) { agent.step() }
            assertEquals(200, agent.stats.pieces)
            val searches = log.infos.filter { " search in " in it }
            assertTrue(searches.isNotEmpty() && searches.all { it.startsWith("API: $kind search") }, "level $level: $searches")
            assertTrue(agent.searchTimes.summary()!!.contains("$kind "), "level $level")
        }
    }

    @Test
    fun plansWithTheQuickSearchWhileFullSearchesAreSlow() {
        var slow = true
        val slowModel = object : ValueModel {  // full searches (more than a shortlist) take 150 ms while slow
            override fun values(boards: FloatArray, ctx: FloatArray, n: Int): FloatArray {
                if (slow && n > Policy.QUICK_SHORTLIST) Thread.sleep(150)
                return model.values(boards, ctx, n)
            }
            override fun close() {}
        }
        log.infos.clear()
        val api = FakeApi(seed = 3, level = 15)
        val agent = agent(api, Policy(slowModel))
        repeat(30) { agent.step() }
        assertTrue(log.infos.any { "planning ahead with the quick search" in it }, "${log.infos}")
        assertTrue(agent.searchTimes.summary()!!.contains("quick ahead "))
        slow = false
        repeat(3 * ApiAgent.PLAN_PROBE_EVERY) { agent.step() }
        assertTrue(log.infos.any { "planning ahead with the full search" in it }, "${log.infos}")
        assertEquals(0, agent.stats.mismatchedPieces)
    }

    @Test
    fun commandsForPaths() {
        assertEquals(listOf("HOLD", "ROTATE_CW", "SHIFT_LEFT", "HARD_DROP"), ApiAgent.commands("HcL"))
        assertEquals(listOf("HARD_DROP"), ApiAgent.commands(""))
    }
}
