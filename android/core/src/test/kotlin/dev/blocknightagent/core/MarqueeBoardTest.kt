package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Marquee Board's placements, rewards and positions after a lock match the training simulator
 * (testdata/vectors/marquee_board.json, export/export_marquee_board.py --engine).
 */
class MarqueeBoardTest {
    private val data = JSONObject(File(ROOT, "testdata/vectors/marquee_board.json").readText())

    private fun board(rows: JSONArray): BooleanArray {
        val b = BooleanArray(MarqueeBoard.W * MarqueeBoard.H)
        for (y in 0 until rows.length()) {
            val r = rows.getString(y)
            for (x in r.indices) if (r[x] == '#') b[y * MarqueeBoard.W + x] = true
        }
        return b
    }

    private fun rows(b: BooleanArray, n: Int) = List(n) { y ->
        String(CharArray(MarqueeBoard.W) { x -> if (b[y * MarqueeBoard.W + x]) '#' else '.' })
    }

    private fun key(hold: Boolean, cells: List<IntArray>) =
        (if (hold) "H" else "-") + cells.map { "${it[0]},${it[1]}" }.sorted().joinToString(" ")

    @Test
    fun placementsRewardsAndPositionsMatchTheSimulator() {
        val t = data.getJSONArray("tape_bottom_up")
        val band = data.getJSONArray("band")
        val spec = MarqueeBoard.Spec.fromRows(List(t.length()) { t.getString(it) }, intArrayOf(band.getInt(0), band.getInt(1)),
            data.getDouble("margin").toFloat(), data.getDouble("gap").toFloat(), data.getDouble("missing").toFloat(),
            data.getDouble("cleared").toFloat(), data.getDouble("gamma").toFloat())
        val cases = data.getJSONArray("cases")
        var checked = 0
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val q = c.getJSONArray("queue")
            val s = MarqueeBoard.State(board(c.getJSONArray("board")), c.getInt("piece"), c.getInt("x"), c.getInt("y"),
                c.getInt("hold"), c.getBoolean("hold_used"), List(q.length()) { q.getInt(it) }, c.getInt("zen"))
            // The simulator lists a hold placement once per (rotation, x) even when cells coincide; compare by cells.
            val ours = MarqueeBoard.afterstates(s).associateBy { key(it.path.startsWith("H"), it.cells) }
            val ps = c.getJSONArray("placements")
            val theirs = HashMap<String, JSONObject>()
            for (k in 0 until ps.length()) {
                val p = ps.getJSONObject(k)
                val cells = p.getJSONArray("cells").let { a -> List(a.length()) { a.getJSONArray(it).let { xy -> intArrayOf(xy.getInt(0), xy.getInt(1)) } } }
                theirs[key(p.getBoolean("hold"), cells)] = p
            }
            assertEquals(theirs.keys, ours.keys, "case $i placements")
            for ((k, p) in theirs) {
                val a = ours.getValue(k)
                assertEquals(p.getDouble("reward").toFloat(), spec.reward(s, a), 1e-3f, "case $i $k reward")
                assertEquals(p.getInt("zen"), a.zenClears, "case $i $k scrolls")
                assertEquals(p.getInt("lines"), a.lines, "case $i $k lines")
                assertEquals(p.getInt("next"), a.next, "case $i $k next")
                val want = p.getJSONArray("rows").let { r -> List(r.length()) { r.getString(it) } }
                assertEquals(want, rows(a.board, want.size), "case $i $k board")
                checked++
            }
        }
        assertTrue(checked > 1000, "only $checked placements")
    }

    @Test
    fun pathsReachTheirCells() {
        // Replays each path's moves with the same rules (no kicks) and checks the hard drop lands on the cells.
        val empty = MarqueeBoard.State(BooleanArray(MarqueeBoard.W * MarqueeBoard.H), 11, MarqueeBoard.spawnX(11),
            MarqueeBoard.spawnY(11) - 1, MarqueeBoard.HOLD_EMPTY, false, listOf(2, 0), 0)
        val after = MarqueeBoard.afterstates(empty)
        assertTrue(after.any { it.path.startsWith("H") } && after.any { !it.path.startsWith("H") })
        for (a in after) {
            var p = if (a.path.startsWith("H")) 2 else 11
            var x = if (a.path.startsWith("H")) MarqueeBoard.spawnX(p) else empty.x
            var y = if (a.path.startsWith("H")) MarqueeBoard.spawnY(p) - 1 else empty.y
            var r = 0
            for (ch in a.path) when (ch) {
                'c' -> r = (r + 1) and 3
                'w' -> r = (r + 3) and 3
                'L' -> x--
                'R' -> x++
            }
            while (MarqueeBoard.fits(empty.board, p, r, x, y - 1)) y--
            val cells = MarqueeBoard.CELLS[p][r].map { "${x + it[0]},${y + it[1]}" }.sorted()
            assertEquals(cells, a.cells.map { "${it[0]},${it[1]}" }.sorted(), a.path)
        }
    }
}
