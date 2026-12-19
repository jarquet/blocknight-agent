package dev.blocknightagent.core

/**
 * The Zen marquee (train/marquee, ADR 0010): a tape of rows saying which cells the stack should fill, so
 * that its gaps spell a message that Zen's 10-row clears scroll along. A marquee model sees the tape as a
 * second input plane and is rewarded per cell; this mirrors train/marquee/train.py `planes` and `rewards`.
 *
 * The tape is aligned with the game: row y of a board after k Zen clears is tape row 10k + y, so a game
 * must be built by the agent from its start.
 */
class Marquee(
    private val tape: List<BooleanArray>,  // bottom-up, true = should be filled
    private val bandStart: Int,
    private val bandEnd: Int,
    private val margin: Float,
    private val gap: Float,
    private val missing: Float,
    private val cleared: Float,
) {
    val length get() = tape.size

    fun want(zenClears: Int, x: Int, y: Int): Boolean =
        tape[Math.floorMod(Rules.ZEN_CLEAR_ROWS * zenClears + y, tape.size)][x]

    /** The target plane (rows 0..23) for a state, written into [out] at [offset]. */
    fun target(state: Rules.State, out: FloatArray, offset: Int) {
        for (y in 0 until Encoder.ROWS) for (x in 0 until Rules.WIDTH) {
            out[offset + y * Rules.WIDTH + x] = if (want(state.zenClears, x, y)) 1f else 0f
        }
    }

    /** The reward for playing [a] from [state]: per placed cell, plus the band cells a Zen clear scrolls away unfilled. */
    fun reward(state: Rules.State, a: Placements.Afterstate): Float {
        val z = state.zenClears
        val cells = a.placement.piece.cells()
        var r = 0f
        for ((x, y) in cells.map { it[0] to it[1] }) {
            if (y < 0 || y >= Rules.HEIGHT) continue
            r += when {
                !want(z, x, y) -> -gap
                x in bandStart until bandEnd -> 1f
                else -> margin
            }
        }
        if (a.state.zenClears > z) {
            val placed = cells.map { it[1] * Rules.WIDTH + it[0] }.toSet()
            for (y in 0 until Rules.ZEN_CLEAR_ROWS) for (x in bandStart until bandEnd) {
                val i = y * Rules.WIDTH + x
                if (want(z, x, y) && state.board[i] == 0 && i !in placed) r -= missing
            }
        }
        return r - cleared * a.linesCleared
    }

    companion object {
        fun fromRows(rows: List<String>, band: IntArray, margin: Float, gap: Float, missing: Float, cleared: Float) =
            Marquee(rows.map { r -> BooleanArray(r.length) { r[it] == '1' } }, band[0], band[1], margin, gap, missing, cleared)
    }
}
