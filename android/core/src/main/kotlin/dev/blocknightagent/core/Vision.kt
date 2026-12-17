package dev.blocknightagent.core

import kotlin.math.roundToInt
import kotlin.math.sqrt

/** A screenshot as packed ARGB pixels (Android Bitmap.getPixels layout). */
/** One screen image; [timeMs] is when it was drawn, on the Device.now() clock, or Long.MIN_VALUE if unknown. */
class Frame(val width: Int, val height: Int, val argb: IntArray, val timeMs: Long = Long.MIN_VALUE) {
    fun rgb(x: Int, y: Int): Int = argb[y * width + x]
}

private fun r(c: Int) = (c shr 16) and 0xff
private fun g(c: Int) = (c shr 8) and 0xff
private fun b(c: Int) = c and 0xff
private fun dist(c: Int, ref: IntArray): Double {
    val dr = r(c) - ref[0]; val dg = g(c) - ref[1]; val db = b(c) - ref[2]
    return sqrt((dr * dr + dg * dg + db * db).toDouble())
}

/** Block Night's dark-theme palette, measured on the S22 goldens (testdata/screens/). */
object Palette {
    val WELL = intArrayOf(25, 26, 37)
    val GHOST = intArrayOf(33, 40, 54)
    val FRAME = intArrayOf(65, 72, 104)
    val DANGER_FRAME = intArrayOf(162, 87, 109)  // the outer frame turns red when any cell is at y >= 16

    /** Cell colours by piece, sampled at (0.3, 0.5) of a cell; the same hues are used for hold and next. */
    val PIECES: Map<PieceType, IntArray> = mapOf(
        PieceType.I to intArrayOf(123, 203, 250),
        PieceType.O to intArrayOf(220, 172, 103),
        PieceType.T to intArrayOf(184, 151, 243),
        PieceType.S to intArrayOf(156, 202, 105),
        PieceType.Z to intArrayOf(242, 116, 140),
        PieceType.J to intArrayOf(120, 159, 242),
        PieceType.L to intArrayOf(250, 155, 99),
    )

    /** The nearest piece colour within [maxDist], or null for background, ghost or anything else. */
    fun classify(c: Int, maxDist: Double = 45.0): PieceType? {
        var best: PieceType? = null
        var bestD = Double.MAX_VALUE
        for ((t, ref) in PIECES) {
            val d = dist(c, ref)
            if (d < bestD) { bestD = d; best = t }
        }
        return if (bestD <= maxDist) best else null
    }
}

/**
 * Where things are on screen. Found once from a frame with an empty well (a new game) and stored;
 * see [detect]. The hold and next boxes are placed relative to the well, in cell units, as measured
 * on the S22 (docs/rules-spec.md §13).
 */
data class Calibration(
    val wellLeft: Double,   // x of the left edge of column 0
    val wellTop: Double,    // y of the top edge of screen row 0 (board row y = 19)
    val cell: Double,       // cell pitch in px
    val frameLeft: Int,     // x of the inner frame line's right edge, for a cheap per-frame check
    val frameY: Int,        // a y on that line
) {
    val wellRight get() = wellLeft + 10 * cell
    val wellBottom get() = wellTop + 20 * cell

    fun cellPoint(col: Int, screenRow: Int, fx: Double = 0.3, fy: Double = 0.5): Pair<Int, Int> =
        (wellLeft + cell * (col + fx)).roundToInt() to (wellTop + cell * (screenRow + fy)).roundToInt()

    /** Hold box, then the 3 next slots: (x0, y0, x1, y1) in px. */
    fun holdRect() = rect(0.42, 0.41, 2.5, 2.16)
    fun nextRects() = listOf(rect(0.42, 3.29, 2.5, 4.59), rect(0.42, 4.59, 2.5, 5.75), rect(0.42, 5.75, 2.5, 6.92))

    private fun rect(dx0: Double, dy0: Double, dx1: Double, dy1: Double) = intArrayOf(
        (wellRight + dx0 * cell).roundToInt(), (wellTop + dy0 * cell).roundToInt(),
        (wellRight + dx1 * cell).roundToInt(), (wellTop + dy1 * cell).roundToInt(),
    )

    /** True if the well frame is still where calibration found it (the game screen is showing, unshifted). */
    fun frameMatches(f: Frame): Boolean = (frameLeft - 2..frameLeft + 1).any { x ->
        x in 0 until f.width && f.rgb(x, frameY).let { dist(it, Palette.FRAME) < 30 || dist(it, Palette.DANGER_FRAME) < 30 }
    }

    companion object {
        /**
         * Find the well on any game screen, from the well's inner frame line: a thin line in the frame colour
         * on each side and on top that stays grey even when the outer frame turns red (danger), and that no
         * piece colour matches. On one row near the top of the well, the two frame-coloured clusters with
         * the widest gap between them are the left and right inner lines; the cell pitch is that gap / 10,
         * rounded to whole px (the game sizes cells in whole px, GameLayout.kt). Returns null if the screen
         * does not show the well.
         */
        fun detect(f: Frame): Calibration? {
            val y = (f.height * 0.30).toInt()
            val clusters = frameClusters((0 until (f.width * 0.85).toInt()).map { f.rgb(it, y) })
            var best: IntArray? = null
            for (i in 0 until clusters.size - 1) {
                val gap = clusters[i + 1][0] - clusters[i][1]
                if (best == null || gap > best[1] - best[0]) best = intArrayOf(clusters[i][1], clusters[i + 1][0])
            }
            val (leftLine, rightLine) = best?.let { it[0] to it[1] } ?: return null
            if (rightLine - leftLine < f.width / 2) return null
            val cell = Math.round((rightLine - leftLine) / 10.0).toDouble()
            val left = leftLine + 1.5
            // Top: the lowest frame-coloured cluster above this row, down column 0's middle.
            val cx = (left + cell * 0.5).roundToInt()
            val colClusters = frameClusters((0 until y).map { f.rgb(cx, it) })
            val topLine = colClusters.lastOrNull()?.get(1) ?: return null
            val cal = Calibration(left, topLine + 2.0, cell, leftLine, y)
            if (cal.wellBottom > f.height || cal.wellRight + 2.5 * cell > f.width) return null
            return cal
        }

        /** Runs of frame-coloured pixels along a line: [start, end] pairs. */
        private fun frameClusters(line: List<Int>): List<IntArray> {
            val out = ArrayList<IntArray>()
            line.forEachIndexed { i, c ->
                if (dist(c, Palette.FRAME) < 20) {
                    val last = out.lastOrNull()
                    if (last != null && last[1] == i - 1) last[1] = i else out += intArrayOf(i, i)
                }
            }
            return out
        }
    }
}

/** What one frame shows. [board] uses piece codes; the active piece is not part of it. */
data class Observation(
    val board: IntArray,             // 10 x 40, rows >= 20 empty
    val active: Rules.Piece?,
    val hold: PieceType?,
    val next: List<PieceType?>,      // 3 previews
    val unknownCells: Int,           // cells that matched no colour (overlays, the countdown digit, ...)
) {
    /** The engine queue the phone can see: the active piece, then the previews. */
    fun queue(): List<PieceType>? {
        val a = active ?: return null
        if (next.any { it == null }) return null
        return listOf(a.type) + next.filterNotNull()
    }
}

object BoardParser {
    /** Grid of the visible well: [screenRow][col] -> piece type, or null for empty/ghost; plus unknown count. */
    fun grid(f: Frame, cal: Calibration): Pair<Array<Array<PieceType?>>, Int> {
        var unknown = 0
        val grid = Array(20) { row ->
            Array(10) { col ->
                val c = patchMean(f, cal, col, row)
                val t = Palette.classify(c)
                if (t == null && dist(c, Palette.WELL) > 25 && dist(c, Palette.GHOST) > 25) unknown++
                t
            }
        }
        return grid to unknown
    }

    private fun patchMean(f: Frame, cal: Calibration, col: Int, row: Int): Int {
        val (cx, cy) = cal.cellPoint(col, row)
        val h = (cal.cell * 0.06).roundToInt().coerceAtLeast(1)
        var sr = 0; var sg = 0; var sb = 0; var n = 0
        for (y in cy - h..cy + h) for (x in cx - h..cx + h) {
            val c = f.rgb(x, y); sr += r(c); sg += g(c); sb += b(c); n++
        }
        return (0xff shl 24) or ((sr / n) shl 16) or ((sg / n) shl 8) or (sb / n)
    }

    /** The piece in a hold/next box: mean colour of its saturated pixels, or null if the box is empty. */
    fun mini(f: Frame, rect: IntArray, minPixels: Int): PieceType? {
        var sr = 0L; var sg = 0L; var sb = 0L; var n = 0
        for (y in rect[1] until rect[3]) for (x in rect[0] until rect[2]) {
            val c = f.rgb(x, y)
            val mx = maxOf(r(c), g(c), b(c)); val mn = minOf(r(c), g(c), b(c))
            if (mx - mn > 60) { sr += r(c); sg += g(c); sb += b(c); n++ }
        }
        if (n < minPixels) return null
        val mean = (0xff shl 24) or ((sr / n).toInt() shl 16) or ((sg / n).toInt() shl 8) or (sb / n).toInt()
        return Palette.classify(mean, maxDist = 50.0)
    }

    /**
     * Find the active piece: unmoved since spawn (rotation 0, spawn column), so search down from the spawn
     * height for the highest position whose visible cells all show that piece's colour. [expected] (from the
     * previous frame's preview) is tried first.
     */
    fun findActive(grid: Array<Array<PieceType?>>, expected: PieceType?): Rules.Piece? {
        val order = listOfNotNull(expected) + PieceType.entries.filter { it != expected }
        var best: Rules.Piece? = null
        for (t in order) {
            for (y in 19 downTo -1) {
                val p = Rules.Piece(t, 0, t.spawnX, y)
                val visible = p.cells().filter { it[1] in 0 until 20 }
                if (visible.size < 2) continue
                if (visible.all { grid[19 - it[1]][it[0]] == t }) {
                    if (best == null || p.y > best.y) best = p
                    break
                }
            }
            if (best != null && t == expected) return best
        }
        return best
    }

    fun parse(f: Frame, cal: Calibration, expected: PieceType? = null): Observation {
        val (grid, unknown) = grid(f, cal)
        val active = findActive(grid, expected)
        val board = Rules.emptyBoard()
        for (row in 0 until 20) for (col in 0 until 10) {
            val t = grid[row][col] ?: continue
            board[(19 - row) * Rules.WIDTH + col] = t.code
        }
        active?.cells()?.forEach { if (it[1] in 0 until 20) board[it[1] * Rules.WIDTH + it[0]] = 0 }
        val minPixels = (cal.cell * cal.cell * 0.25).toInt()
        val hold = mini(f, cal.holdRect(), minPixels)
        val next = cal.nextRects().map { mini(f, it, minPixels) }
        return Observation(board, active, hold, next, unknown)
    }
}
