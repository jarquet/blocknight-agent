package dev.blocknightagent.core

import kotlin.test.Test
import kotlin.test.assertEquals

/** The Marathon points models: their extra inputs, and the reward they were trained on (eval/harness.py). */
class PointsTest {
    private val zero = object : ValueModel {
        override fun values(boards: FloatArray, ctx: FloatArray, n: Int) = FloatArray(n)
        override fun close() {}
    }

    /** Four full rows except column 9 (and one cell above), and an I piece in the queue: dropping it vertically there is a Tetris. */
    private fun tetrisReady(b2b: Boolean): Rules.State {
        val board = IntArray(Rules.WIDTH * Rules.HEIGHT)
        for (y in 0 until 4) for (x in 0 until 9) board[y * Rules.WIDTH + x] = PieceType.O.code
        board[4 * Rules.WIDTH] = PieceType.O.code  // one cell left over, so it is not also a perfect clear
        val queue = ObservedQueue(listOf(PieceType.I, PieceType.O, PieceType.T, PieceType.L))
        val spawn = Rules.newGame(Rules.Config(mode = Rules.Mode.MARATHON, queue = queue)).active!!
        return Rules.observed(Rules.Config(mode = Rules.Mode.MARATHON, queue = queue), board, spawn, hold = null,
            backToBack = b2b, combo = -1)
    }

    @Test
    fun pointsModelValuesATetrisAtEightAndTwelveBackToBack() {
        for ((b2b, expected) in listOf(false to 8f, true to 12f)) {
            val state = tetrisReady(b2b)
            val policy = Policy(zero, ModelSpec("p", context = 18, reward = "points"))
            val choice = policy.choose(state)!!
            assertEquals(4, choice.afterstate.linesCleared)
            assertEquals(expected, policy.reward(state, choice.afterstate))
        }
        // A lines model scores the same Tetris as 4.
        val state = tetrisReady(false)
        val lines = Policy(zero, ModelSpec("l"))
        assertEquals(4f, lines.reward(state, lines.choose(state)!!.afterstate))
    }

    @Test
    fun eighteenInputsAddBackToBackAndCombo() {
        val s = tetrisReady(true).copy(combo = 3)
        val out = FloatArray(18)
        Encoder.context(s, out, 0, 18)
        assertEquals(1f, out[16])
        assertEquals(0.4f, out[17])
        val short = FloatArray(16)
        Encoder.context(s, short, 0)  // the v1 layout is unchanged
        assertEquals(1f, short[PieceType.I.code - 1])
    }
}
