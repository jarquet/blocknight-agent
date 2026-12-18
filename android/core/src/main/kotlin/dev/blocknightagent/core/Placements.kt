package dev.blocknightagent.core

import dev.blocknightagent.core.Rules.Piece
import dev.blocknightagent.core.Rules.State

/**
 * The agent's action set: optional hold, then 0–2 rotations at the spawn height, then shifts, then a hard
 * drop (ADR 0002). A port of `hard_drop_placements` and `afterstate` in `sim/reference/placements.py`.
 *
 * Paths use Block Night's tokens: a leading `H` = hold, `c`/`w` = rotate CW/CCW, `L`/`R` = shift.
 * The trailing hard drop is implied.
 */
object Placements {
    val ROTATION_SEQUENCES = listOf("", "c", "cc", "w")

    data class Placement(
        val hold: Boolean,
        val path: String,
        val piece: Piece,
        val lastWasRotation: Boolean,
        val lastKick: Int,
    )

    data class Afterstate(
        val placement: Placement,
        val linesCleared: Int,
        val toppedOut: Boolean, // lock-out, a Zen clear caused by this lock, or a hold block-out
        val state: State,       // after lock and spawn (the next piece active, if the queue knows it)
    )

    fun hardDrop(state: State): List<Placement> {
        if (state.active == null) return emptyList()
        val out = hardDropFrom(state, hold = false).toMutableList()
        val after = Rules.holdNow(state)
        if (after?.active != null && after.outcome == Rules.OUTCOME_PLAYING) out += hardDropFrom(after, hold = true)
        return out
    }

    private fun hardDropFrom(state: State, hold: Boolean): List<Placement> {
        val board = state.board
        val seen = HashSet<Set<Int>>()
        val found = ArrayList<Triple<Int, Int, Placement>>()
        ROTATION_SEQUENCES.forEachIndexed { seqIndex, seq ->
            var s: State? = state
            for (token in seq) s = s?.let { Rules.rotateStep(it, if (token == 'c') 1 else -1) }
            if (s == null) return@forEachIndexed
            val rotated = s.active!!
            data class Column(val p: Piece, val shifts: String, val lastRot: Boolean, val lastKick: Int)
            val columns = mutableListOf(Column(rotated, "", s.lastWasRotation, s.lastKick))
            for ((dx, token) in listOf(-1 to 'L', 1 to 'R')) {
                var p = rotated
                var path = ""
                while (true) {
                    p = Rules.tryShift(board, p, dx) ?: break
                    path += token
                    columns += Column(p, path, false, -1)
                }
            }
            for (c in columns) {
                // A misread board can put the observed piece where it cannot be (overlapping cells, or partly
                // off the well): dropping it would lock cells outside the board, so skip it.
                if (!Rules.canPlace(board, c.p)) continue
                val rows = Rules.dropDistance(board, c.p)
                val final = c.p.copy(y = c.p.y - rows)
                val (lastRot, lastKick) = if (rows > 0) false to -1 else c.lastRot to c.lastKick
                val key = final.cells().map { it[1] * Rules.WIDTH + it[0] }.toSet()
                if (!seen.add(key)) continue
                val prefix = if (hold) "H" else ""
                found += Triple(seqIndex, final.x, Placement(hold, prefix + seq + c.shifts, final, lastRot, lastKick))
            }
        }
        return found.sortedWith(compareBy({ it.first }, { it.second })).map { it.third }
    }

    fun apply(state: State, placement: Placement): State {
        val s = if (placement.hold) Rules.holdNow(state) ?: error("hold not allowed here") else state
        return s.copy(active = placement.piece, lastWasRotation = placement.lastWasRotation, lastKick = placement.lastKick)
    }

    fun afterstate(state: State, placement: Placement): Afterstate {
        val next = Rules.lockAndSpawn(apply(state, placement))
        val topped = next.zenClears > state.zenClears || next.outcome != Rules.OUTCOME_PLAYING
        return Afterstate(placement, next.lines - state.lines, topped, next)
    }

    /**
     * A move planned while the previous piece fell, replayed on the state seen now. The piece may have fallen
     * since (fast gravity): the plan stands only if the same keys still put it exactly where planned.
     */
    fun replay(state: State, planned: Placement): Afterstate? =
        afterstates(state).firstOrNull { it.placement.path == planned.path && it.placement.piece == planned.piece }

    fun afterstates(state: State): List<Afterstate> = hardDrop(state).map { afterstate(state, it) }
}
