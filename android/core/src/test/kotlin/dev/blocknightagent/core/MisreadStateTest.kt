package dev.blocknightagent.core

import kotlin.test.Test
import kotlin.test.assertTrue

/** A misread frame can hand the agent a piece where no piece can be; the search must not lock it there. */
class MisreadStateTest {
    private val queue = ObservedQueue(listOf(PieceType.T, PieceType.I, PieceType.O, PieceType.L))

    @Test
    fun pieceBelowTheFloorYieldsNoImpossiblePlacement() {
        val board = IntArray(Rules.WIDTH * Rules.HEIGHT)
        val active = Rules.Piece(PieceType.T, 0, 3, -2)
        val state = Rules.observed(Rules.Config(queue = queue), board, active, hold = null)
        // Used to throw ArrayIndexOutOfBoundsException in Rules.placeCells.
        val afterstates = Placements.afterstates(state)
        assertTrue(afterstates.all { Rules.canPlace(board, it.placement.piece) })
    }

    @Test
    fun pieceOverlappingTheStackYieldsNoImpossiblePlacement() {
        val board = IntArray(Rules.WIDTH * Rules.HEIGHT)
        for (y in 0 until 4) for (x in 0 until Rules.WIDTH - 1) board[y * Rules.WIDTH + x] = PieceType.O.code
        val active = Rules.Piece(PieceType.T, 0, 3, 1)
        val state = Rules.observed(Rules.Config(queue = queue), board, active, hold = null)
        val afterstates = Placements.afterstates(state)
        assertTrue(afterstates.all { Rules.canPlace(board, it.placement.piece) })
    }
}
