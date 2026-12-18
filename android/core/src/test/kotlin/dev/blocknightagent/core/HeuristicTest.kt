package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import dev.blocknightagent.core.EngineVectorTest.Companion.parseBoard
import dev.blocknightagent.core.EngineVectorTest.Companion.pieceOf
import org.json.JSONObject
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The baseline features and the quick search (testdata/vectors/heuristic.json, scripts/make_heuristic_vectors.py). */
class HeuristicTest {
    private val data = JSONObject(File(ROOT, "testdata/vectors/heuristic.json").readText())

    private fun states() = (0 until data.getJSONArray("cases").length()).map { i ->
        val c = data.getJSONArray("cases").getJSONObject(i)
        val queue = c.getString("queue").map { PieceType.ofName(it) }
        val hold = if (c.isNull("hold")) null else PieceType.valueOf(c.getString("hold"))
        c to Rules.observed(Rules.Config(queue = ObservedQueue(queue)), parseBoard(c.getJSONArray("board")),
            pieceOf(c.getJSONObject("active")), hold)
    }

    @Test
    fun weightsMatchTheBaseline() {
        val w = data.getJSONArray("weights")
        for (i in 0 until w.length()) assertEquals(w.getDouble(i).toFloat(), Heuristic.WEIGHTS[i], "weight $i")
    }

    @Test
    fun featuresAndChoicesMatchTheBaseline() {
        var placements = 0
        for ((c, state) in states()) {
            val expected = c.getJSONObject("placements")
            val after = Placements.afterstates(state)
            assertEquals(expected.length(), after.size, "placements for ${c.getJSONArray("board")}")
            for (a in after) {
                val want = expected.getJSONArray(a.placement.path)
                val got = Heuristic.features(state, a)
                for (k in 0 until 13) assertEquals(want.getDouble(k), got[k].toDouble(), 1e-3,
                    "feature $k of ${a.placement.path} on ${c.getJSONArray("board")}")
                placements++
            }
            val best = after.maxBy { Heuristic.score(Heuristic.features(state, it)) }
            assertEquals(c.getString("path"), best.placement.path)
        }
        println("heuristic parity: ${states().size} positions, $placements placements")
    }

    @Test
    fun quickSearchMostlyAgreesWithTheFullSearch() {
        OnnxValueModel(File(ROOT, "export/value_marathon_points.onnx").readBytes(), threads = 1, context = 18).use { m ->
            val policy = Policy(m, ModelSpec("value_marathon_points", context = 18, reward = "points", mode = "marathon"))
            var same = 0
            var total = 0
            for ((_, state) in states()) {
                val full = policy.choose(state)!!
                val quick = policy.chooseQuick(state)!!
                assertEquals(full.candidates, quick.candidates)
                assertTrue(quick.q <= full.q + 1e-4, "the shortlist can't beat the full search")
                if (quick.afterstate.placement.path == full.afterstate.placement.path) same++
                total++
            }
            println("quick search picks the full search's move in $same of $total positions")
            assertTrue(same >= total * 0.7, "$same of $total")
        }
    }
}
