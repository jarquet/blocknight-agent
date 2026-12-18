package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import dev.blocknightagent.core.EngineVectorTest.Companion.parseBoard
import dev.blocknightagent.core.EngineVectorTest.Companion.pieceOf
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The ONNX model on the JVM build of ONNX Runtime (same Java API as onnxruntime-android). */
class PolicyTest {
    private val model = OnnxValueModel(File(ROOT, "export/value_v1.onnx").readBytes(), threads = 1)

    @AfterTest
    fun close() = model.close()

    @Test
    fun valueNetMatchesParityVectors() {
        val data = JSONObject(File(ROOT, "testdata/vectors/value_v1.json").readText())
        val cases = data.getJSONArray("cases")
        val n = cases.length()
        val boards = FloatArray(n * Encoder.ROWS * Rules.WIDTH)
        val ctx = FloatArray(n * Encoder.CONTEXT)
        for (i in 0 until n) {
            val c = cases.getJSONObject(i)
            val rows = c.getJSONArray("rows_bottom_up")
            for (y in 0 until Encoder.ROWS) rows.getString(y).forEachIndexed { x, ch ->
                boards[i * Encoder.ROWS * Rules.WIDTH + y * Rules.WIDTH + x] = if (ch == '#') 1f else 0f
            }
            val cx = c.getJSONArray("ctx")
            for (k in 0 until Encoder.CONTEXT) ctx[i * Encoder.CONTEXT + k] = cx.getDouble(k).toFloat()
        }
        val got = model.values(boards, ctx, n)
        val tol = data.getDouble("tolerance")
        var worst = 0.0
        for (i in 0 until n) worst = maxOf(worst, abs(got[i] - cases.getJSONObject(i).getDouble("value")))
        println("value parity: $n vectors, max abs error $worst")
        assertTrue(worst < tol, "max abs error $worst")
    }

    @Test
    fun policyPicksTheSamePlacementAsTraining() {
        val data = JSONObject(File(ROOT, "testdata/vectors/policy_v1.json").readText())
        val policy = Policy(model, ModelSpec("value_v1", gamma = data.getDouble("gamma").toFloat()))
        val cases = data.getJSONArray("cases")
        var same = 0
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val queue = c.getString("queue").map { PieceType.ofName(it) }
            val hold = if (c.isNull("hold")) null else PieceType.valueOf(c.getString("hold"))
            val state = Rules.observed(Rules.Config(queue = ObservedQueue(queue)), parseBoard(c.getJSONArray("board")),
                pieceOf(c.getJSONObject("active")), hold)
            val choice = policy.choose(state)!!
            assertEquals(c.getInt("candidates"), choice.candidates, "case $i candidates")
            assertEquals(c.getDouble("q"), choice.q.toDouble(), 1e-3, "case $i q")
            if (choice.afterstate.placement.path == c.getString("path")) {
                same++
            } else {
                // Only a near-tie may resolve differently between PyTorch and ONNX Runtime.
                assertTrue(c.getDouble("margin") < 1e-3, "case $i: ${choice.afterstate.placement.path} != ${c.getString("path")}")
            }
        }
        println("policy: $same / ${cases.length()} identical choices")
    }

    @Test
    fun eightyAfterstatesAreFast() {
        val n = 80
        val boards = FloatArray(n * Encoder.ROWS * Rules.WIDTH) { if (it % 3 == 0) 1f else 0f }
        val ctx = FloatArray(n * Encoder.CONTEXT)
        repeat(20) { model.values(boards, ctx, n) }
        val times = (0 until 100).map {
            val t = System.nanoTime()
            model.values(boards, ctx, n)
            (System.nanoTime() - t) / 1e6
        }.sorted()
        println("80 afterstates, 1 thread: median ${times[50]} ms")
        assertTrue(times[50] < 20.0)
    }
}
