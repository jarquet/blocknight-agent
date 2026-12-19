package dev.blocknightagent.core

/**
 * Marquee Board (ADR 0011): the Block Night API build's 20 x 80 board (40 visible rows) with twelve pieces,
 * played with hard drops only. A port of train/marquee_board/sim.py, which the model was trained on:
 * a placement is hold or not, a rotation reached at the spawn position without a wall kick, a run of
 * shifts along the spawn row, then a hard drop. Topping out removes the bottom 7 rows.
 */
object MarqueeBoard {
    const val W = 20
    const val H = 80
    const val VISIBLE = 40
    const val CLEAR_ROWS = 7
    const val ROWS = 44      // network input rows
    const val CONTEXT = 26   // next (12), hold (12 + empty), hold used
    const val HOLD_EMPTY = 12
    val NAMES = listOf("I", "O", "T", "S", "Z", "J", "L", "MONO", "DOMINO", "TRI_I", "TRI_V", "SPLIT")

    private val SMALL_ROWS = mapOf(
        "MONO" to listOf("...", ".X.", "..."),
        "DOMINO" to listOf("...", ".XX", "..."),
        "TRI_I" to listOf("...", "XXX", "..."),
        "TRI_V" to listOf(".X.", ".XX", "..."),
        "SPLIT" to listOf("...", "X.X", "..."),
    )

    /** [piece][rot] -> cells (dx, dy) from the bottom-left of the piece's box, as in the game. */
    val CELLS: Array<Array<List<IntArray>>> = Array(NAMES.size) { i ->
        if (i < 7) Array(4) { r -> PieceType.entries[i].cells(r).map { it.copyOf() } }
        else {
            var cells = SMALL_ROWS.getValue(NAMES[i]).flatMapIndexed { row, text ->
                text.mapIndexedNotNull { col, ch -> if (ch == 'X') intArrayOf(col, 2 - row) else null }
            }
            Array(4) {
                val now = cells
                cells = cells.map { intArrayOf(it[1] - 1 + 1, -(it[0] - 1) + 1) }
                now
            }
        }
    }

    /** False for a rotation whose cells only repeat a lower rotation's (sim.py DISTINCT). */
    val DISTINCT: Array<BooleanArray> = Array(NAMES.size) { i ->
        val seen = ArrayList<List<Pair<Int, Int>>>()
        BooleanArray(4) { r ->
            val cs = CELLS[i][r].map { it[0] to it[1] }.sortedWith(compareBy({ it.second }, { it.first }))
            val norm = cs.map { (it.first - cs[0].first) to (it.second - cs[0].second) }
            val fresh = norm !in seen
            seen += norm
            fresh
        }
    }

    fun spawnX(p: Int) = (if (p == 1) 4 else 3) + (W - 10) / 2
    fun spawnY(p: Int) = (if (p == 1) 20 else 19) + VISIBLE - 20

    fun pieceIndex(name: String): Int = NAMES.indexOf(name).also { require(it >= 0) { "unknown piece $name" } }

    /** A position as the game reports it. [queue] is the preview, the next piece to spawn first. */
    class State(
        val board: BooleanArray,  // W x H, row-major from the bottom
        val piece: Int,
        val x: Int,
        val y: Int,
        val hold: Int,            // HOLD_EMPTY = none
        val holdUsed: Boolean,
        val queue: List<Int>,
        val zenClears: Int,
    )

    /** One placement: how to reach it, the cells it fills and the position after it locks. */
    class After(
        val path: String,            // H (hold), c / w (rotate), L / R (shift); then a hard drop
        val cells: List<IntArray>,   // where the piece lands
        val board: BooleanArray,     // after line clears, a top-out clear and any spawn clears
        val zenClears: Int,
        val next: Int,               // the piece that spawns next (-1 if the preview does not say)
        val hold: Int,
        val lines: Int,
        val blockOut: Boolean,
    )

    fun fits(board: BooleanArray, p: Int, rot: Int, x: Int, y: Int): Boolean {
        for (c in CELLS[p][rot and 3]) {
            val cx = x + c[0]
            val cy = y + c[1]
            if (cx < 0 || cx >= W || cy < 0 || cy >= H || board[cy * W + cx]) return false
        }
        return true
    }

    fun afterstates(s: State): List<After> {
        val out = ArrayList<After>()
        for (h in 0..1) {
            val holdEmpty = s.hold == HOLD_EMPTY
            if (h == 1 && s.holdUsed) continue
            val p = if (h == 0) s.piece else if (holdEmpty) s.queue.firstOrNull() ?: continue else s.hold
            val sx = if (h == 0) s.x else spawnX(p)
            var sy = if (h == 0) s.y else spawnY(p)
            if (h == 1) {
                if (!fits(s.board, p, 0, sx, sy)) continue
                if (fits(s.board, p, 0, sx, sy - 1)) sy -= 1
            }
            val at = BooleanArray(4) { fits(s.board, p, it, sx, sy) }
            val rotOk = booleanArrayOf(at[0], at[1], at[2] && (at[1] || at[3]), at[3])
            // Queue after this placement: a hold from an empty slot uses up the first preview.
            val queueLeft = if (h == 1 && holdEmpty) s.queue.drop(1) else s.queue
            val newHold = if (h == 1) s.piece else s.hold
            for (r in 0..3) {
                if (!rotOk[r] || !DISTINCT[p][r]) continue
                val turn = when (r) { 1 -> "c"; 2 -> if (at[1]) "cc" else "ww"; 3 -> "w"; else -> "" }
                val rotPath = (if (h == 1) "H" else "") + turn
                for (dir in intArrayOf(-1, 1)) {
                    var x = if (dir < 0) sx else sx + 1
                    while (fits(s.board, p, r, x, sy)) {
                        val shift = (if (x < sx) "L" else "R").repeat(kotlin.math.abs(x - sx))
                        out += place(s, p, r, x, sy, rotPath + shift, newHold, queueLeft)
                        x += dir
                    }
                }
            }
        }
        return out
    }

    private fun place(s: State, p: Int, rot: Int, x: Int, y0: Int, path: String, hold: Int, queue: List<Int>): After {
        var y = y0
        while (fits(s.board, p, rot, x, y - 1)) y--
        val cells = CELLS[p][rot].map { intArrayOf(x + it[0], y + it[1]) }
        var board = s.board.copyOf()
        for (c in cells) board[c[1] * W + c[0]] = true
        val full = (0 until H).filter { row -> (0 until W).all { board[row * W + it] } }
        board = removeRows(board, full.toSet())
        var zen = s.zenClears
        if (cells.all { it[1] >= VISIBLE }) { board = removeRows(board, (0 until CLEAR_ROWS).toSet()); zen++ }
        val next = queue.firstOrNull() ?: -1
        var blockOut = false
        if (next >= 0) {
            var attempt = 0
            while (!fits(board, next, 0, spawnX(next), spawnY(next))) {
                if (attempt++ >= 4) { blockOut = true; break }
                board = removeRows(board, (0 until CLEAR_ROWS).toSet()); zen++
            }
        }
        return After(path, cells, board, zen, next, hold, full.size, blockOut)
    }

    private fun removeRows(board: BooleanArray, rows: Set<Int>): BooleanArray {
        if (rows.isEmpty()) return board
        val out = BooleanArray(W * H)
        var to = 0
        for (y in 0 until H) {
            if (y in rows) continue
            System.arraycopy(board, y * W, out, to * W, W)
            to++
        }
        return out
    }

    /** The message to build: tape rows (bottom first) and the reward's weights, from the model's sidecar. */
    class Spec(
        val tape: List<BooleanArray>,
        val bandStart: Int,
        val bandEnd: Int,
        val margin: Float,
        val gap: Float,
        val missing: Float,
        val cleared: Float,
        val gamma: Float,
    ) {
        /** Row y of a board after [zen] scrolls is tape row 7 zen + y (the game starts at the tape's start). */
        fun want(zen: Int, x: Int, y: Int) = tape[Math.floorMod(CLEAR_ROWS * zen + y, tape.size)][x]

        fun reward(s: State, a: After): Float {
            var r = 0f
            for (c in a.cells) {
                val (x, y) = c[0] to c[1]
                r += when {
                    !want(s.zenClears, x, y) -> -gap
                    x in bandStart until bandEnd -> 1f
                    else -> margin
                }
            }
            if (a.zenClears > s.zenClears) {
                val placed = a.cells.map { it[1] * W + it[0] }.toSet()
                for (y in 0 until CLEAR_ROWS) for (x in bandStart until bandEnd) {
                    val i = y * W + x
                    if (want(s.zenClears, x, y) && !s.board[i] && i !in placed) r -= missing
                }
            }
            return r - cleared * a.lines
        }

        /** The network's input for [a]: occupancy and target planes, rows 0..ROWS-1, and the context. */
        fun encode(a: After, boards: FloatArray, bOff: Int, ctx: FloatArray, cOff: Int) {
            val plane = ROWS * W
            for (y in 0 until ROWS) for (x in 0 until W) {
                boards[bOff + y * W + x] = if (a.board[y * W + x]) 1f else 0f
                boards[bOff + plane + y * W + x] = if (want(a.zenClears, x, y)) 1f else 0f
            }
            java.util.Arrays.fill(ctx, cOff, cOff + CONTEXT, 0f)
            if (a.next >= 0) ctx[cOff + a.next] = 1f
            ctx[cOff + 12 + a.hold] = 1f
            // hold used: always false once the piece has locked
        }

        companion object {
            fun fromRows(rows: List<String>, band: IntArray, margin: Float, gap: Float, missing: Float, cleared: Float,
                         gamma: Float) =
                Spec(rows.map { r -> BooleanArray(r.length) { r[it] == '1' } }, band[0], band[1], margin, gap, missing,
                    cleared, gamma)
        }
    }

    /** The best placement: reward plus discounted value; null if there is none. */
    class Chooser(private val model: ValueModel, val spec: Spec) {
        var lastModelMs = 0.0
        var lastCount = 0

        fun choose(s: State): After? {
            val after = afterstates(s)
            if (after.isEmpty()) return null
            // Batches padded to a multiple of 32: ONNX Runtime sets up again for every new batch size.
            val n = (after.size + 31) / 32 * 32
            val boards = FloatArray(n * 2 * ROWS * W)
            val ctx = FloatArray(n * CONTEXT)
            after.forEachIndexed { i, a -> spec.encode(a, boards, i * 2 * ROWS * W, ctx, i * CONTEXT) }
            val t = System.nanoTime()
            val v = model.values(boards, ctx, n)
            lastModelMs = (System.nanoTime() - t) / 1e6
            lastCount = after.size
            var best = 0
            var bestQ = Float.NEGATIVE_INFINITY
            after.forEachIndexed { i, a ->
                val q = spec.reward(s, a) + if (a.blockOut) -spec.cleared else spec.gamma * v[i]
                if (q > bestQ) { bestQ = q; best = i }
            }
            return after[best]
        }
    }
}
