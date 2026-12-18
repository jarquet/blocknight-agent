package dev.blocknightagent.core

/**
 * The linear baseline's hand-made placement features (train/baseline_cem/features.py) and its CEM weights
 * (train/baseline_cem/weights.json). Scoring a placement takes microseconds, so the agent uses it to
 * shortlist placements when there is no time to ask the model about all of them (ADR 0009).
 */
object Heuristic {
    const val FIELD_ROWS = 24

    /** weights.json "weights", in feature order; checked against testdata/vectors/heuristic.json. */
    val WEIGHTS = floatArrayOf(
        -17.1326847076416f, -7.327638149261475f, -16.411060333251953f, -52.72914505004883f, -8.836177825927734f,
        -8.038680076599121f, -2.150092363357544f, -66.75933837890625f, 0.6034882664680481f, -8.655830383300781f,
        13.092451095581055f, -0.23304767906665802f, -1000000.0f,
    )

    /** landing height, eroded cells, row/col transitions, holes, wells, hole depth, rows with holes,
     *  aggregate height, bumpiness, max height, lines, topped out. */
    fun features(before: Rules.State, a: Placements.Afterstate): FloatArray {
        val p = a.placement.piece
        val shape = p.type.cells(p.rot)
        val w = Rules.WIDTH
        var ySum = 0
        var eroded = 0
        for (c in shape) {
            val y = p.y + c[1]
            ySum += y
            if (a.linesCleared > 0) {
                // This cell's row was completed if the board's cells there plus the piece's fill it.
                var n = 0
                for (x in 0 until w) if (before.board[y * w + x] != 0) n++
                for (d in shape) if (p.y + d[1] == y) n++
                if (n == w) eroded++
            }
        }
        val f = FloatArray(13)
        f[0] = ySum / 4f + 1f
        f[1] = (a.linesCleared * eroded).toFloat()
        boardFeatures(a.state.board, f, 2)
        f[11] = a.linesCleared.toFloat()
        f[12] = if (a.toppedOut) 1f else 0f
        return f
    }

    fun score(f: FloatArray): Float {
        var s = 0f
        for (i in f.indices) s += f[i] * WEIGHTS[i]
        return s
    }

    /** Features 2..10 of the bottom [FIELD_ROWS] rows of [board], written to out[offset until offset + 9]. */
    fun boardFeatures(board: IntArray, out: FloatArray, offset: Int) {
        val w = Rules.WIDTH
        fun filled(x: Int, y: Int) = board[y * w + x] != 0
        val heights = IntArray(w)
        var top = 0
        for (x in 0 until w) {
            var y = FIELD_ROWS - 1
            while (y >= 0 && !filled(x, y)) y--
            heights[x] = y + 1
            if (y + 1 > top) top = y + 1
        }
        var rowTr = 0
        for (y in 0 until top) {
            var prev = true  // the left wall
            for (x in 0 until w) { val c = filled(x, y); if (c != prev) rowTr++; prev = c }
            if (!prev) rowTr++  // the right wall
        }
        var colTr = 0
        var holes = 0
        var holeDepth = 0
        var rowsWithHoles = 0
        val rowHasHole = BooleanArray(FIELD_ROWS)
        for (x in 0 until w) {
            var prev = true  // the floor
            for (y in 0 until FIELD_ROWS) { val c = filled(x, y); if (c != prev) colTr++; prev = c }
            var above = 0  // filled cells above, scanning down
            for (y in FIELD_ROWS - 1 downTo 0) {
                if (filled(x, y)) above++
                else if (above > 0) { holes++; holeDepth += above; rowHasHole[y] = true }
            }
        }
        for (r in rowHasHole) if (r) rowsWithHoles++
        var wells = 0
        for (x in 0 until w) {
            var depth = 0
            for (y in FIELD_ROWS - 1 downTo 0) {
                val well = !filled(x, y) && (x == 0 || filled(x - 1, y)) && (x == w - 1 || filled(x + 1, y))
                if (well) { depth++; wells += depth } else depth = 0
            }
        }
        var bump = 0
        for (x in 1 until w) bump += kotlin.math.abs(heights[x] - heights[x - 1])
        out[offset] = rowTr.toFloat()
        out[offset + 1] = colTr.toFloat()
        out[offset + 2] = holes.toFloat()
        out[offset + 3] = wells.toFloat()
        out[offset + 4] = holeDepth.toFloat()
        out[offset + 5] = rowsWithHoles.toFloat()
        out[offset + 6] = heights.sum().toFloat()
        out[offset + 7] = bump.toFloat()
        out[offset + 8] = top.toFloat()
    }
}
