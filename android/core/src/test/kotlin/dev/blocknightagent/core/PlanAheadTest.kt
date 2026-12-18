package dev.blocknightagent.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

/** A move planned during the previous piece still applies after the new piece has fallen, unless it lands elsewhere. */
class PlanAheadTest {
    private val queue = ObservedQueue(listOf(PieceType.T, PieceType.I, PieceType.O, PieceType.L))

    private fun state(board: IntArray, y: Int): Rules.State {
        val spawn = Rules.newGame(Rules.Config(queue = queue)).active!!
        return Rules.observed(Rules.Config(queue = queue), board, spawn.copy(y = y), hold = null)
    }

    @Test
    fun plannedMoveSurvivesAFall() {
        val board = IntArray(Rules.WIDTH * Rules.HEIGHT)
        val atSpawn = state(board, Rules.newGame(Rules.Config(queue = queue)).active!!.y)
        val plan = Placements.afterstates(atSpawn).first { it.placement.path.contains('L') }.placement
        val fallen = state(board, atSpawn.active!!.y - 10)
        val replayed = assertNotNull(Placements.replay(fallen, plan))
        assertEquals(plan.piece, replayed.placement.piece)
    }

    @Test
    fun plannedMoveIsDroppedWhenThePieceCanNoLongerGetThere() {
        // A wall of filled cells in columns 0..2, rows 0..5: a piece that has fallen to row 2 cannot shift left.
        val board = IntArray(Rules.WIDTH * Rules.HEIGHT)
        for (y in 0 until 6) for (x in 0 until 3) board[y * Rules.WIDTH + x] = PieceType.O.code
        val spawnY = Rules.newGame(Rules.Config(queue = queue)).active!!.y
        val plan = Placements.afterstates(state(board, spawnY)).first { it.placement.path.endsWith("LLL") }.placement
        assertNull(Placements.replay(state(board, 2), plan))
    }
}
