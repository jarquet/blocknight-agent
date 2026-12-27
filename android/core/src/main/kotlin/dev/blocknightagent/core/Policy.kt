package dev.blocknightagent.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/** Network input for one afterstate (train/value_rl/model.py `encode`; ADR 0005). */
object Encoder {
    const val ROWS = 24
    const val CONTEXT = 16

    /** Board rows 0..23 (row 0 = bottom), 1 = filled, written into [out] at [offset]. */
    fun board(state: Rules.State, out: FloatArray, offset: Int) {
        for (y in 0 until ROWS) for (x in 0 until Rules.WIDTH) {
            out[offset + y * Rules.WIDTH + x] = if (state.board[y * Rules.WIDTH + x] != 0) 1f else 0f
        }
    }

    /**
     * One-hot next (active) piece, one-hot hold (index 0 = empty), hold_used; with [size] 18 (the Marathon
     * points models) also back-to-back and min(combo + 1, 10) / 10.
     */
    fun context(state: Rules.State, out: FloatArray, offset: Int, size: Int = CONTEXT) {
        java.util.Arrays.fill(out, offset, offset + size, 0f)
        state.active?.let { out[offset + it.type.code - 1] = 1f }
        out[offset + 7 + (state.hold?.code ?: 0)] = 1f
        out[offset + 15] = if (state.holdUsed) 1f else 0f
        if (size >= 18) {
            out[offset + 16] = if (state.backToBack) 1f else 0f
            out[offset + 17] = (state.combo + 1).coerceIn(0, 10) / 10f
        }
    }
}

/** Scores a batch of encoded afterstates. */
interface ValueModel : AutoCloseable {
    fun values(boards: FloatArray, ctx: FloatArray, n: Int): FloatArray
}

/** The exported value net (export/value_v1.onnx) on ONNX Runtime's CPU provider. */
class OnnxValueModel(
    modelBytes: ByteArray,
    threads: Int = 2,
    private val context: Int = Encoder.CONTEXT,
    private val planes: Int = 1,  // 2 for a marquee model: occupancy and target
    private val rows: Int = Encoder.ROWS,     // 44 x 20 for Marquee Board
    private val width: Int = Rules.WIDTH,
) : ValueModel {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelBytes,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            // By default ONNX Runtime's worker threads spin between runs, holding cores the game and this app's
            // message thread need; on a throttled phone that delayed the game's messages by ~200 ms (ADR 0009).
            addConfigEntry("session.intra_op.allow_spinning", "0")
        },
    )

    override fun values(boards: FloatArray, ctx: FloatArray, n: Int): FloatArray {
        val boardShape = longArrayOf(n.toLong(), planes.toLong(), rows.toLong(), width.toLong())
        val ctxShape = longArrayOf(n.toLong(), context.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(boards, 0, n * planes * rows * width), boardShape).use { b ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(ctx, 0, n * context), ctxShape).use { c ->
                session.run(mapOf("board" to b, "ctx" to c)).use { result ->
                    // One value per row, or (the Adversary) one row of values each: then all of them in a row.
                    val v = result[0].value
                    if (v is FloatArray) return v.copyOf()
                    @Suppress("UNCHECKED_CAST")
                    val rows = v as Array<FloatArray>
                    return FloatArray(rows.sumOf { it.size }).also { out ->
                        var at = 0
                        for (r in rows) { r.copyInto(out, at); at += r.size }
                    }
                }
            }
        }
    }

    override fun close() = session.close()
}

/** What a trained model expects (export/<name>.json): its input size, what it was rewarded for, and gamma. */
data class ModelSpec(
    val name: String,
    val context: Int = Encoder.CONTEXT,
    val reward: String = "lines",   // "lines", "points" = points / (100 x level) (Marathon), or "marquee"
    val gamma: Float = 0.99f,
    val mode: String = "zen",
    val planes: Int = 1,
    val marquee: Marquee? = null,   // for reward "marquee": the tape and the reward's weights
    val marqueeBoard: MarqueeBoard.Spec? = null,  // mode "marquee_board": plays only Marquee Board games
) {
    val rows: Int get() = if (marqueeBoard != null) MarqueeBoard.ROWS else Encoder.ROWS
    val width: Int get() = if (marqueeBoard != null) MarqueeBoard.W else Rules.WIDTH
}

/**
 * One-ply greedy policy: argmax over placements of reward + gamma * V(afterstate); a top-out scores its reward
 * only. The reward is lines cleared, or for a points model the points scored / (100 x level) (eval/harness.py).
 */
class Policy(private val model: ValueModel, val spec: ModelSpec = ModelSpec("value_v1")) {
    private val gamma = spec.gamma
    val name get() = spec.name

    private val marquee = spec.marquee
    private val plane = Encoder.ROWS * Rules.WIDTH

    fun reward(state: Rules.State, a: Placements.Afterstate): Float = when {
        marquee != null -> marquee.reward(state, a)
        spec.reward == "points" -> (a.state.score - state.score) / (100f * state.level)
        else -> a.linesCleared.toFloat()
    }

    /** Whether the game ends after [a]: a top-out, except that the marquee lives on Zen's clears. */
    private fun ends(a: Placements.Afterstate) =
        if (marquee != null) a.state.outcome != Rules.OUTCOME_PLAYING else a.toppedOut

    private fun encode(after: List<Placements.Afterstate>, boards: FloatArray, ctx: FloatArray) {
        val c = spec.context
        after.forEachIndexed { i, a ->
            Encoder.board(a.state, boards, i * spec.planes * plane)
            marquee?.target(a.state, boards, i * spec.planes * plane + plane)
            Encoder.context(a.state, ctx, i * c, c)
        }
    }

    data class Choice(val afterstate: Placements.Afterstate, val q: Float, val candidates: Int)

    /** How long the last [choose] spent finding placements, and in the model (ms, for the timing log). */
    var lastPlacementsMs = 0.0; private set
    var lastModelMs = 0.0; private set

    fun choose(state: Rules.State): Choice? {
        val t0 = System.nanoTime()
        val after = Placements.afterstates(state)
        lastPlacementsMs = (System.nanoTime() - t0) / 1e6
        lastModelMs = 0.0
        if (after.isEmpty()) return null
        val n = after.size
        val boards = FloatArray(n * spec.planes * plane)
        val ctx = FloatArray(n * spec.context)
        encode(after, boards, ctx)
        val t1 = System.nanoTime()
        val v = model.values(boards, ctx, n)
        lastModelMs = (System.nanoTime() - t1) / 1e6
        var best = 0
        var bestQ = Float.NEGATIVE_INFINITY
        after.forEachIndexed { i, a ->
            val q = reward(state, a) + if (ends(a)) 0f else gamma * v[i]
            if (q > bestQ) { bestQ = q; best = i }  // first maximum wins, like torch.argmax
        }
        return Choice(after[best], bestQ, n)
    }

    /**
     * The quick search, for when the piece is already falling fast: the baseline heuristic shortlists the
     * [shortlist] best placements in microseconds, and the model chooses among those (ADR 0009).
     */
    fun chooseQuick(state: Rules.State, shortlist: Int = QUICK_SHORTLIST): Choice? {
        if (marquee != null) return choose(state)  // the heuristic shortlist knows nothing of the marquee
        val t0 = System.nanoTime()
        val all = Placements.afterstates(state)
        if (all.isEmpty()) { lastPlacementsMs = (System.nanoTime() - t0) / 1e6; lastModelMs = 0.0; return null }
        val scores = FloatArray(all.size) { Heuristic.score(Heuristic.features(state, all[it])) }  // once each
        val after = all.indices.sortedByDescending { scores[it] }.take(shortlist).map { all[it] }
        lastPlacementsMs = (System.nanoTime() - t0) / 1e6
        val n = after.size
        val boards = FloatArray(n * spec.planes * plane)
        val ctx = FloatArray(n * spec.context)
        encode(after, boards, ctx)
        val t1 = System.nanoTime()
        val v = model.values(boards, ctx, n)
        lastModelMs = (System.nanoTime() - t1) / 1e6
        var best = 0
        var bestQ = Float.NEGATIVE_INFINITY
        after.forEachIndexed { i, a ->
            val q = reward(state, a) + if (ends(a)) 0f else gamma * v[i]
            if (q > bestQ) { bestQ = q; best = i }
        }
        return Choice(after[best], bestQ, all.size)
    }

    companion object {
        const val QUICK_SHORTLIST = 12  // 6 matched the full search on 90.0% of moves, 12 on 97.4% (eval/quick_search.py)
    }
}
