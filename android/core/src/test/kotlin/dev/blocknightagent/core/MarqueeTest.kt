package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import dev.blocknightagent.core.EngineVectorTest.Companion.parseBoard
import dev.blocknightagent.core.EngineVectorTest.Companion.pieceOf
import org.json.JSONObject
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals

/** The marquee's reward matches training (testdata/vectors/marquee.json, scripts/make_marquee_vectors.py). */
class MarqueeTest {
    private val data = JSONObject(File(ROOT, "testdata/vectors/marquee.json").readText())

    private fun marquee(): Marquee {
        val t = data.getJSONArray("tape_bottom_up")
        val band = data.getJSONArray("band")
        return Marquee.fromRows(List(t.length()) { t.getString(it) }, intArrayOf(band.getInt(0), band.getInt(1)),
            data.getDouble("margin").toFloat(), data.getDouble("gap").toFloat(), data.getDouble("missing").toFloat(),
            data.getDouble("cleared").toFloat())
    }

    @Test
    fun rewardsMatchTraining() {
        val m = marquee()
        val cases = data.getJSONArray("cases")
        var checked = 0
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val queue = c.getString("queue").map { PieceType.ofName(it) }
            val hold = if (c.isNull("hold")) null else PieceType.ofName(c.getString("hold")[0])
            val state = Rules.observed(Rules.Config(queue = ObservedQueue(queue)), parseBoard(c.getJSONArray("board")),
                pieceOf(c.getJSONObject("active")), hold, zenClears = c.getInt("zen_clears"))
            val want = HashMap<String, Double>()
            val ps = c.getJSONArray("placements")
            for (k in 0 until ps.length()) {
                val p = ps.getJSONObject(k)
                val cells = p.getJSONArray("cells")
                val key = (0 until cells.length()).map { cells.getJSONArray(it).let { a -> a.getInt(0) to a.getInt(1) } }
                    .sortedWith(compareBy({ it.first }, { it.second })).toString()
                want[key] = p.getDouble("reward")
            }
            val after = Placements.afterstates(state)
            val key = { a: Placements.Afterstate -> a.placement.piece.cells().map { it[0] to it[1] }
                .sortedWith(compareBy({ it.first }, { it.second })).toString() }
            // Hold can reach the same cells (an O holding an O): compare the sets of cells reached.
            assertEquals(want.keys, after.map(key).toSet(), "placements in case $i")
            for (a in after) {
                val key = key(a)
                val expected = want[key] ?: error("case $i: no vector for $key")
                assertEquals(expected, m.reward(state, a).toDouble(), 1e-3, "case $i, $key")
                checked++
            }
        }
        println("marquee reward parity: ${cases.length()} positions, $checked placements")
    }
}
