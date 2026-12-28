package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Player vs Adversary against whole turns of simulated matches (testdata/vectors/match_turns.json). */
class MatchTest {
    private val playerModel = OnnxValueModel(File(ROOT, "export/match_player.onnx").readBytes(), 1, Match.PLAYER_CONTEXT)
    private val adversaryModel = OnnxValueModel(File(ROOT, "export/match_adversary.onnx").readBytes(), 1, Match.ADVERSARY_CONTEXT)
    private val player = Match.Player(playerModel)
    private val adversary = Match.Adversary(adversaryModel, Match.ChanceTable(File(ROOT, "export/match_chance.bin").readBytes()))

    @AfterTest
    fun close() { playerModel.close(); adversaryModel.close() }

    private fun board(rows: List<String>) = Rules.emptyBoard().also { b ->
        rows.forEachIndexed { y, r -> r.forEachIndexed { x, c -> if (c == '#') b[y * Rules.WIDTH + x] = 8 } }
    }

    private fun JSONObject.rows(key: String) = getJSONArray(key).let { a -> List(a.length()) { a.getString(it) } }
    private fun JSONObject.piece(key: String) = if (isNull(key)) null else PieceType.valueOf(getString(key))

    private fun history(t: JSONObject, picks: String, since: String, run: String) = Match.History(t.getString(picks).map { it - '0' },
        t.getJSONArray(since).let { a -> List(a.length()) { a.getInt(it) } }, t.getInt(run))

    @Test
    fun turnsMatchTheSimulator() {
        val data = JSONObject(File(ROOT, "testdata/vectors/match_turns.json").readText())
        val tol = data.getDouble("tolerance")
        val turns = data.getJSONArray("turns")
        var worst = 0.0
        var samePlace = 0
        var worstOdds = 0.0
        var picks = 0
        for (i in 0 until turns.length()) {
            val t = turns.getJSONObject(i)
            val b = board(t.rows("rows"))
            val active = t.piece("active")!!
            val before = history(t, "picks", "since", "run")
            val dial = t.getDouble("dial")
            val info = Match.Info(before, t.getInt("cap"), 2, dial)
            val pieces = t.getInt("pieces")
            if (!t.getBoolean("first")) {
                val q = adversary.values(b, active, info, pieces)
                val p = adversary.odds(q, dial)
                for (s in 0 until 7) {
                    worst = maxOf(worst, abs(q[s] - t.getJSONArray("q").getDouble(s)))
                    worstOdds = maxOf(worstOdds, abs(p[s] - t.getJSONArray("odds").getDouble(s)))
                }
                assertTrue(abs(p.sum() - 1) < 1e-9)
                picks++
            }
            val next = t.piece("next")!!
            val c = player.choose(Match.spawned(b, active, next), history(t, "picks_after", "since_after", "run_after"), info.cap, pieces)!!
            assertTrue(!c.afterstate.placement.hold)
            assertEquals(t.getInt("candidates"), c.candidates, "turn $i candidates")
            worst = maxOf(worst, abs(c.logit - t.getDouble("logit")))
            val got = (0 until 22).map { y -> String(CharArray(10) { x -> if (c.afterstate.state.board[y * 10 + x] != 0) '#' else '.' }) }
            if (got == t.rows("after")) samePlace++ else assertTrue(t.getDouble("margin") < 2 * tol, "turn $i: another placement, margin ${t.getDouble("margin")}")
        }
        println("match turns: ${turns.length()}, $picks picks, $samePlace identical placements, max abs error $worst, in the odds $worstOdds")
        assertTrue(worst < tol, "max abs error $worst")
        assertTrue(worstOdds < 0.005, "max abs error in the odds $worstOdds")
    }

    /** A pretend game: after a lock it asks for odds, shows the drawn piece, and spawns the next. */
    private class FakeGame : GameApi {
        override val connected = true
        val states = ArrayDeque<ApiState>()
        val sent = ArrayList<List<String>>()
        val odds = ArrayList<Pair<Int, DoubleArray>>()
        override fun await(afterSeq: Long, timeoutMs: Long) = states.removeFirstOrNull()
        override fun send(seq: Long, commands: List<String>) { sent += commands }
        override fun pick(position: Int, odds: DoubleArray) { this.odds += position to odds }
    }

    @Test
    fun theAgentSendsOddsOnceAndPlaysThePlan() {
        val game = FakeGame()
        val stats = Stats()
        val quiet = object : AgentLog { override fun info(msg: String) {}; override fun warn(msg: String) {} }
        val agent = MatchAgent(game, quiet, stats, adversary, player)
        val h = Match.History(emptyList(), List(7) { 0 }, 0)
        fun s(seq: Long, active: Rules.Piece?, next: List<PieceType>, open: Int, phase: String = "PLAYING") = ApiState(seq, phase,
            "ADVERSARY", 1, Rules.emptyBoard(), active, null, false, next, 5, 0, match = Match.Info(h, 4800, open, 0.03))
        game.states += s(1, null, listOf(PieceType.T), 7)
        game.states += s(2, null, listOf(PieceType.T), 7)  // the same open position again
        repeat(2) { assertTrue(agent.step()) }
        assertEquals(1, game.odds.size)
        assertEquals(7, game.odds[0].first)
        assertTrue(abs(game.odds[0].second.sum() - 1) < 1e-9)
        game.states += s(3, null, listOf(PieceType.T, PieceType.L), -1)  // the game drew an L
        assertTrue(agent.step())
        assertEquals(0, game.sent.size)
        game.states += s(4, Rules.Piece(PieceType.T, 0, 3, 18), listOf(PieceType.L), -1)
        assertTrue(agent.step())
        assertEquals(1, game.sent.size)
        assertEquals("HARD_DROP", game.sent[0].last())
        assertEquals(1, stats.plannedAhead)
        game.states += s(5, null, emptyList(), -1, phase = "RESULT")
        assertEquals(false, agent.step())
        // The game was killed and resumed from before the odds: its numbering starts again, and they are sent again.
        game.states += s(2, null, listOf(PieceType.T), 7)
        assertTrue(agent.step())
        assertEquals(2, game.odds.size)
    }
}
