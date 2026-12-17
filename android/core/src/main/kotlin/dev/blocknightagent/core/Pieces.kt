package dev.blocknightagent.core

/**
 * Tetromino shapes, SRS kicks and spawn positions (docs/rules-spec.md §2–3).
 * A port of `sim/reference/pieces.py`. Offsets are from the bottom-left of the piece's bounding box, y up.
 */
enum class PieceType(val code: Int) {
    I(1), O(2), T(3), S(4), Z(5), J(6), L(7);

    val spawnX: Int get() = if (this == O) 4 else 3
    val spawnY: Int get() = if (this == O) 20 else 19

    /** The 4 cells (dx, dy) of this piece in rotation [rot]. */
    fun cells(rot: Int): Array<IntArray> = SHAPES[ordinal][rot and 3]

    companion object {
        fun ofCode(code: Int): PieceType = entries[code - 1]
        fun ofName(name: Char): PieceType = valueOf(name.toString())

        private val SPAWN_3X3 = mapOf(
            T to listOf(".X.", "XXX", "..."),
            S to listOf(".XX", "XX.", "..."),
            Z to listOf("XX.", ".XX", "..."),
            J to listOf("X..", "XXX", "..."),
            L to listOf("..X", "XXX", "..."),
        )
        private val I_STATES = arrayOf(
            arrayOf(intArrayOf(0, 1), intArrayOf(1, 1), intArrayOf(2, 1), intArrayOf(3, 1)),
            arrayOf(intArrayOf(2, 0), intArrayOf(2, 1), intArrayOf(2, 2), intArrayOf(2, 3)),
            arrayOf(intArrayOf(0, 2), intArrayOf(1, 2), intArrayOf(2, 2), intArrayOf(3, 2)),
            arrayOf(intArrayOf(1, 0), intArrayOf(1, 1), intArrayOf(1, 2), intArrayOf(1, 3)),
        )

        private val SHAPES: Array<Array<Array<IntArray>>> = Array(7) { i ->
            when (val t = entries[i]) {
                O -> Array(4) { arrayOf(intArrayOf(0, 0), intArrayOf(1, 0), intArrayOf(0, 1), intArrayOf(1, 1)) }
                I -> I_STATES
                else -> {
                    var state = SPAWN_3X3.getValue(t).flatMapIndexed { row, text ->
                        text.mapIndexedNotNull { col, ch -> if (ch == 'X') intArrayOf(col, 2 - row) else null }
                    }
                    Array(4) {
                        val out = state.toTypedArray()
                        // Clockwise about the box centre (1, 1): (x, y) -> (y, 2 - x).
                        state = state.map { intArrayOf(it[1], 2 - it[0]) }
                        out
                    }
                }
            }
        }

        private fun table(vararg xy: Int): Array<IntArray> = Array(xy.size / 2) { intArrayOf(xy[2 * it], xy[2 * it + 1]) }

        private val ZERO_R = table(0, 0, -1, 0, -1, 1, 0, -2, -1, -2)
        private val R_ZERO = table(0, 0, 1, 0, 1, -1, 0, 2, 1, 2)
        private val TWO_L = table(0, 0, 1, 0, 1, 1, 0, -2, 1, -2)
        private val L_ZERO = table(0, 0, -1, 0, -1, -1, 0, 2, -1, 2)

        private val JLSTZ_KICKS = mapOf(
            0 to 1 to ZERO_R, 2 to 1 to ZERO_R,
            1 to 0 to R_ZERO, 1 to 2 to R_ZERO,
            2 to 3 to TWO_L, 0 to 3 to TWO_L,
            3 to 2 to L_ZERO, 3 to 0 to L_ZERO,
        )
        private val I_KICKS = mapOf(
            0 to 1 to table(0, 0, -2, 0, 1, 0, -2, -1, 1, 2),
            1 to 0 to table(0, 0, 2, 0, -1, 0, 2, 1, -1, -2),
            1 to 2 to table(0, 0, -1, 0, 2, 0, -1, 2, 2, -1),
            2 to 1 to table(0, 0, 1, 0, -2, 0, 1, -2, -2, 1),
            2 to 3 to table(0, 0, 2, 0, -1, 0, 2, 1, -1, -2),
            3 to 2 to table(0, 0, -2, 0, 1, 0, -2, -1, 1, 2),
            3 to 0 to table(0, 0, 1, 0, -2, 0, 1, -2, -2, 1),
            0 to 3 to table(0, 0, -1, 0, 2, 0, -1, 2, 2, -1),
        )

        fun kicks(piece: PieceType, from: Int, to: Int): Array<IntArray> {
            require(piece != O) { "O does not rotate" }
            val t = if (piece == I) I_KICKS else JLSTZ_KICKS
            return t.getValue((from and 3) to (to and 3))
        }
    }
}
