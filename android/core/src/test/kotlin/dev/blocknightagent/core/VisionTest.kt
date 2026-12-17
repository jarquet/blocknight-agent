package dev.blocknightagent.core

import dev.blocknightagent.core.EngineVectorTest.Companion.ROOT
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The board parser on the golden screenshots from the S22 (testdata/screens/). */
class VisionTest {
    companion object {
        fun frame(name: String): Frame {
            val img = ImageIO.read(File(ROOT, "testdata/screens/$name"))
            val px = img.getRGB(0, 0, img.width, img.height, null, 0, img.width)
            return Frame(img.width, img.height, px)
        }

        /** Calibrated once from the new-game screen, as the app does. */
        val CAL: Calibration by lazy { Calibration.detect(frame("zen_playing_buttons_empty_board.jpg"))!! }

        /** Visible rows top first, '.' = empty; the active piece excluded. */
        fun rows(board: IntArray): List<String> = (19 downTo 0).map { y ->
            (0 until 10).joinToString("") { x -> board[y * 10 + x].let { if (it == 0) "." else PieceType.ofCode(it).name } }
        }

        val EMPTY_ROW = ".".repeat(10)
    }

    @Test
    fun calibrationMatchesMeasuredGeometry() {
        val cal = CAL
        println("calibration: $cal")
        assertEquals(89.5, cal.wellLeft, 1.0)
        assertEquals(370.0, cal.wellTop, 1.0)
        assertEquals(73.0, cal.cell, 0.2)
        // The same geometry is found on every game screen, mid-game and in danger too, and the frame check passes.
        for (name in listOf("zen_countdown_new_game.jpg", "zen_stack_mid_game.png", "zen_danger_before_clear.png",
                "zen_after_clear.png", "zen_spawn_column_stack.png")) {
            val again = Calibration.detect(frame(name))!!
            assertEquals(cal.wellLeft, again.wellLeft, 1.0, name)
            assertEquals(cal.wellTop, again.wellTop, 1.0, name)
            assertEquals(cal.cell, again.cell, 0.2, name)
            assertTrue(cal.frameMatches(frame(name)), name)
        }
    }

    @Test
    fun midGame() {
        val obs = BoardParser.parse(frame("zen_stack_mid_game.png"), CAL)
        assertEquals(Rules.Piece(PieceType.I, 0, 3, 10), obs.active)
        assertEquals(PieceType.I, obs.hold)
        assertEquals(listOf(PieceType.Z, PieceType.J, PieceType.L), obs.next)
        val want = List(10) { EMPTY_ROW } + listOf(
            "....T.....",
            "...TTT....",
            "....SS....",
            "...SS.....",
            "....OO....",
            "....OO....",
            "....OO....",
            ".SS.OOZZ..",
            "SSL.T.JZZ.",
            "LLLTTTJJJ.",
        )
        assertEquals(want, rows(obs.board))
        assertEquals(0, obs.unknownCells)
        assertEquals(listOf(PieceType.I, PieceType.Z, PieceType.J, PieceType.L), obs.queue())
    }

    @Test
    fun dangerBeforeZenClear() {
        val obs = BoardParser.parse(frame("zen_danger_before_clear.png"), CAL)
        assertEquals(Rules.Piece(PieceType.T, 0, 3, 18), obs.active)  // at spawn, point hidden above the well
        assertEquals(PieceType.I, obs.hold)
        assertEquals(listOf(PieceType.Z, PieceType.I, PieceType.S), obs.next)
        val want = listOf(
            EMPTY_ROW,
            "....OO....",
            "....OO....",
            ".....L....",
            "...LLL....",
            "...J......",
            "...JJJ....",
            "...ZZ.....",
            "....ZZ....",
            "...IIII...",
            "....T.....",
            "...TTT....",
            "....SS....",
            "...SS.....",
            "....OO....",
            "....OO....",
            "....OO....",
            ".SS.OOZZ..",
            "SSL.T.JZZ.",
            "LLLTTTJJJ.",
        )
        assertEquals(want, rows(obs.board))
    }

    @Test
    fun afterZenClear() {
        val obs = BoardParser.parse(frame("zen_after_clear.png"), CAL)
        assertEquals(Rules.Piece(PieceType.Z, 0, 3, 18), obs.active)
        assertEquals(PieceType.I, obs.hold)
        assertEquals(listOf(PieceType.I, PieceType.S, PieceType.L), obs.next)
        val want = List(9) { EMPTY_ROW } + listOf(  // the ghost at rows 7-8 reads as empty
            "....T.....",
            "...TTT....",
            "....OO....",
            "....OO....",
            ".....L....",
            "...LLL....",
            "...J......",
            "...JJJ....",
            "...ZZ.....",
            "....ZZ....",
            "...IIII...",
        )
        assertEquals(want, rows(obs.board))
    }

    @Test
    fun newGameBoardIsEmpty() {
        val obs = BoardParser.parse(frame("zen_playing_buttons_empty_board.jpg"), CAL)
        assertEquals(PieceType.T, obs.active?.type)
        assertNull(obs.hold)
        assertEquals(listOf(PieceType.S, PieceType.J, PieceType.L), obs.next)
        assertEquals(List(20) { EMPTY_ROW }, rows(obs.board))
    }

    @Test
    fun deviceScreenFromFirstRun() {
        val obs = BoardParser.parse(frame("zen_spawn_column_stack.png"), CAL)
        assertEquals(Rules.Piece(PieceType.L, 0, 3, 16), obs.active)  // fell a row before the frame
        assertNull(obs.hold)                                           // the empty box's dashed outline
        assertEquals(listOf(PieceType.J, PieceType.Z, PieceType.O), obs.next)
        assertEquals(0, obs.unknownCells)
        val rows = rows(obs.board)
        assertEquals(List(6) { EMPTY_ROW }, rows.take(6))               // the ghost reads as empty
        assertEquals("....T.....", rows[19])
        assertEquals("...LLL....", rows[16])
    }

    @Test
    fun nonGameScreensFailCalibration() {
        for (name in listOf("home.jpg", "run_over_result_sheet.png", "free_play_menu_top.jpg")) {
            val cal = Calibration.detect(frame(name))
            if (cal != null) assertTrue(kotlin.math.abs(cal.cell - 73.0) > 1, "$name calibrated as a game screen")
        }
        assertNotNull(CAL)
    }
}
