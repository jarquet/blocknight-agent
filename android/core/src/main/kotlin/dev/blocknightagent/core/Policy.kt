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

    /** One-hot next (active) piece, one-hot hold (index 0 = empty), hold_used. */
    fun context(state: Rules.State, out: FloatArray, offset: Int) {
        java.util.Arrays.fill(out, offset, offset + CONTEXT, 0f)
        state.active?.let { out[offset + it.type.code - 1] = 1f }
        out[offset + 7 + (state.hold?.code ?: 0)] = 1f
        out[offset + 15] = if (state.holdUsed) 1f else 0f
    }
}

/** Scores a batch of encoded afterstates. */
interface ValueModel : AutoCloseable {
    fun values(boards: FloatArray, ctx: FloatArray, n: Int): FloatArray
}

/** The exported value net (export/value_v1.onnx) on ONNX Runtime's CPU provider. */
class OnnxValueModel(modelBytes: ByteArray, threads: Int = 2) : ValueModel {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelBytes,
        OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads) },
    )

    override fun values(boards: FloatArray, ctx: FloatArray, n: Int): FloatArray {
        val boardShape = longArrayOf(n.toLong(), 1, Encoder.ROWS.toLong(), Rules.WIDTH.toLong())
        val ctxShape = longArrayOf(n.toLong(), Encoder.CONTEXT.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(boards, 0, n * Encoder.ROWS * Rules.WIDTH), boardShape).use { b ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(ctx, 0, n * Encoder.CONTEXT), ctxShape).use { c ->
                session.run(mapOf("board" to b, "ctx" to c)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    return (result[0].value as FloatArray).copyOf()
                }
            }
        }
    }

    override fun close() = session.close()
}

/** One-ply greedy policy: argmax over placements of lines + gamma * V(afterstate); a top-out scores its lines only. */
class Policy(private val model: ValueModel, private val gamma: Float = 0.99f) {
    data class Choice(val afterstate: Placements.Afterstate, val q: Float, val candidates: Int)

    fun choose(state: Rules.State): Choice? {
        val after = Placements.afterstates(state)
        if (after.isEmpty()) return null
        val n = after.size
        val boards = FloatArray(n * Encoder.ROWS * Rules.WIDTH)
        val ctx = FloatArray(n * Encoder.CONTEXT)
        after.forEachIndexed { i, a ->
            Encoder.board(a.state, boards, i * Encoder.ROWS * Rules.WIDTH)
            Encoder.context(a.state, ctx, i * Encoder.CONTEXT)
        }
        val v = model.values(boards, ctx, n)
        var best = 0
        var bestQ = Float.NEGATIVE_INFINITY
        after.forEachIndexed { i, a ->
            val q = a.linesCleared + if (a.toppedOut) 0f else gamma * v[i]
            if (q > bestQ) { bestQ = q; best = i }  // first maximum wins, like torch.argmax
        }
        return Choice(after[best], bestQ, n)
    }
}
