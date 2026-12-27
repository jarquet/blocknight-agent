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

    private fun history(t: JSONObject) = Match.History(t.getString("picks").map { it - '0' },
        t.getJSONArray("since").let { a -> List(a.length()) { a.getInt(it) } }, t.getInt("run"), t.getInt("left"))

    @Test
    fun turnsMatchTheSimulator() {
        val data = JSONObject(File(ROOT, "testdata/vectors/match_turns.json").readText())
        val tol = data.getDouble("tolerance")
        val turns = data.getJSONArray("turns")
        var worst = 0.0
        var samePlace = 0
        var picks = 0
        for (i in 0 until turns.length()) {
            val t = turns.getJSONObject(i)
            val b = board(t.rows("rows"))
            val active = t.piece("active")!!
            val hold = t.piece("hold")
            val filler = t.piece("filler")
            val before = history(t)
            val would = BooleanArray(7) { t.getInt("would") shr it and 1 == 1 }
            val info = Match.Info(before, would, t.getInt("cap"), 2, filler)
            val pieces = t.getInt("pieces")
            val pick = t.piece("pick")!!
            var after = before
            if (!t.getBoolean("first")) {
                val q = adversary.values(b, active, hold, info, pieces)
                val pv = player.penaltyValues({ Match.spawned(b, active, hold, it, filler) }, before, info.cap, pieces)
                for (s in 0 until 7) {
                    worst = maxOf(worst, abs(q[s] - t.getJSONArray("q").getDouble(s)))
                    val want = t.getJSONArray("penalty_values").getDouble(s)
                    if (abs(want) < 1e5) worst = maxOf(worst, abs(pv[s] - want)) else assertEquals(want, pv[s].toDouble(), "turn $i shape $s")
                }
                val chosen = if (before.penaltyLeft > 0) pv.indices.maxBy { pv[it] } else adversary.pick(q, would)
                assertEquals(pick, PieceType.entries[chosen], "turn $i: the pick")
                after = before.after(chosen, would[chosen])
                picks++
            }
            val c = player.choose(Match.spawned(b, active, hold, pick, filler), after, info.cap, pieces)!!
            assertEquals(t.getInt("candidates"), c.candidates, "turn $i candidates")
            worst = maxOf(worst, abs(c.logit - t.getDouble("logit")))
            val got = (0 until 22).map { y -> String(CharArray(10) { x -> if (c.afterstate.state.board[y * 10 + x] != 0) '#' else '.' }) }
            if (got == t.rows("after")) samePlace++ else assertTrue(t.getDouble("margin") < 2 * tol, "turn $i: another placement, margin ${t.getDouble("margin")}")
        }
        println("match turns: ${turns.length()}, $picks picks, $samePlace identical placements, max abs error $worst")
        assertTrue(worst < tol, "max abs error $worst")
    }

    /** The app's copy of the history follows the game's rule vectors. */
    @Test
    fun historyFollowsTheRule() {
        val cases = JSONObject(File(ROOT, "testdata/vectors/match_rule.json").readText()).getJSONArray("cases")
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            var h = Match.History(emptyList(), List(7) { 0 }, 0, 0)
            c.getString("picks").forEachIndexed { k, ch ->
                val s = ch - '0'
                h = h.after(s, c.getJSONArray("would").getInt(k) shr s and 1 == 1)
                assertEquals(c.getString("left")[k] - '0', h.penaltyLeft, "case $i pick $k")
            }
            assertTrue(h.n <= Match.WINDOW)
        }
    }

    /** A pretend game: after a lock it opens a pick, and a move answers the plan made with it. */
    private class FakeGame : GameApi {
        override val connected = true
        val states = ArrayDeque<ApiState>()
        val sent = ArrayList<List<String>>()
        val picks = ArrayList<Pair<Int, String>>()
        override fun await(afterSeq: Long, timeoutMs: Long) = states.removeFirstOrNull()
        override fun send(seq: Long, commands: List<String>) { sent += commands }
        override fun pick(position: Int, shape: String) { picks += position to shape }
    }

    @Test
    fun theAgentPicksOnceAndPlaysThePlan() {
        val game = FakeGame()
        val stats = Stats()
        val quiet = object : AgentLog { override fun info(msg: String) {}; override fun warn(msg: String) {} }
        val agent = MatchAgent(game, quiet, stats, adversary, player)
        val h = Match.History(emptyList(), List(7) { 0 }, 0, 0)
        val none = BooleanArray(7)
        fun s(seq: Long, active: Rules.Piece?, next: List<PieceType>, h: Match.History, open: Int, phase: String = "PLAYING") = ApiState(seq, phase,
            "ADVERSARY", 1, Rules.emptyBoard(), active, null, false, next, 5, 0, match = Match.Info(h, none, 1000, open, PieceType.J))
        game.states += s(1, null, listOf(PieceType.T), h, 7)
        game.states += s(2, null, listOf(PieceType.T), h, 7)  // the same open pick again
        repeat(2) { assertTrue(agent.step()) }
        assertEquals(1, game.picks.size)
        assertEquals(7, game.picks[0].first)
        val pick = PieceType.valueOf(game.picks[0].second)
        game.states += s(3, Rules.Piece(PieceType.T, 0, 3, 18), listOf(pick), h.after(pick.code - 1, false), -1)
        assertTrue(agent.step())
        assertEquals(1, game.sent.size)
        assertEquals("HARD_DROP", game.sent[0].last())
        assertEquals(1, stats.plannedAhead)
        game.states += s(4, null, emptyList(), h, -1, phase = "RESULT")
        assertEquals(false, agent.step())
        // The game was killed and resumed from before the pick: its numbering starts again, and the pick is sent again.
        game.states += s(2, null, listOf(PieceType.T), h, 7)
        assertTrue(agent.step())
        assertEquals(2, game.picks.size)
    }
}
