package dev.blocknightagent.core

/**
 * Step-mode rules engine: a port of the parts of `sim/reference/engine.py` that placement-level play
 * uses (Engine.lockAndSpawn, hold, shifts, rotations, hard drop; no ticks, gravity or lock delay).
 * The reference sim is the source of truth; `EngineVectorTest` checks this port against the shared
 * vectors in testdata/vectors/.
 *
 * Board: 10 x 40 IntArray, index = y * 10 + x, y = 0 at the bottom; 0 = empty, 1..7 = piece codes.
 */
object Rules {
    const val WIDTH = 10
    const val HEIGHT = 40
    const val VISIBLE = 20
    const val ZEN_CLEAR_ROWS = 10

    const val OUTCOME_PLAYING = 0
    const val OUTCOME_BLOCK_OUT = 10
    const val OUTCOME_LOCK_OUT = 11

    private val LINE_POINTS = intArrayOf(0, 100, 300, 500, 800)
    private val SPIN_FULL_POINTS = intArrayOf(400, 800, 1200, 1600)
    private val SPIN_MINI_POINTS = intArrayOf(100, 200, 400)
    private val PERFECT_POINTS = intArrayOf(800, 1200, 1800, 2000)

    enum class Mode { ZEN, MARATHON }
    enum class Spin { NONE, MINI, FULL }

    data class Config(
        val mode: Mode = Mode.ZEN,
        val speed: Int = 1,
        val allowHold: Boolean = true,
        val queue: PieceQueue,
    )

    data class Piece(val type: PieceType, val rot: Int, val x: Int, val y: Int) {
        fun cells(): List<IntArray> = type.cells(rot).map { intArrayOf(x + it[0], y + it[1]) }
    }

    /** Immutable game state. [active] is null after a loss, or when the queue has no next piece. */
    class State(
        val config: Config,
        val board: IntArray,
        val active: Piece?,
        val nextIndex: Int = 0,
        val hold: PieceType? = null,
        val holdUsed: Boolean = false,
        val lastWasRotation: Boolean = false,
        val lastKick: Int = -1,
        val combo: Int = -1,
        val streak: Int = 0,
        val maxStreak: Int = 0,
        val backToBack: Boolean = false,
        val score: Long = 0,
        val lines: Int = 0,
        val pieces: Int = 0,
        val quads: Int = 0,
        val tspins: Int = 0,
        val perfectClears: Int = 0,
        val zenClears: Int = 0,
        val outcome: Int = OUTCOME_PLAYING,
    ) {
        val level: Int get() = if (config.mode == Mode.MARATHON) minOf(15, config.speed + lines / 10) else config.speed

        fun copy(
            board: IntArray = this.board, active: Piece? = this.active, nextIndex: Int = this.nextIndex,
            hold: PieceType? = this.hold, holdUsed: Boolean = this.holdUsed,
            lastWasRotation: Boolean = this.lastWasRotation, lastKick: Int = this.lastKick, combo: Int = this.combo,
            streak: Int = this.streak, maxStreak: Int = this.maxStreak, backToBack: Boolean = this.backToBack,
            score: Long = this.score, lines: Int = this.lines, pieces: Int = this.pieces, quads: Int = this.quads,
            tspins: Int = this.tspins, perfectClears: Int = this.perfectClears, zenClears: Int = this.zenClears,
            outcome: Int = this.outcome,
        ) = State(config, board, active, nextIndex, hold, holdUsed, lastWasRotation, lastKick, combo, streak,
            maxStreak, backToBack, score, lines, pieces, quads, tspins, perfectClears, zenClears, outcome)
    }

    // ------------------------------------------------------------------ board helpers

    fun emptyBoard() = IntArray(WIDTH * HEIGHT)

    fun canPlace(board: IntArray, type: PieceType, rot: Int, x: Int, y: Int): Boolean {
        for (c in type.cells(rot)) {
            val cx = x + c[0]
            val cy = y + c[1]
            if (cx < 0 || cx >= WIDTH || cy < 0 || cy >= HEIGHT) return false
            if (board[cy * WIDTH + cx] != 0) return false
        }
        return true
    }

    fun canPlace(board: IntArray, p: Piece) = canPlace(board, p.type, p.rot, p.x, p.y)

    fun isGrounded(board: IntArray, p: Piece) = !canPlace(board, p.type, p.rot, p.x, p.y - 1)

    /** The rotated piece and the kick index used, or null if every kick test fails. */
    fun tryRotate(board: IntArray, p: Piece, direction: Int): Pair<Piece, Int>? {
        if (p.type == PieceType.O) return null
        val to = (p.rot + direction) and 3
        PieceType.kicks(p.type, p.rot, to).forEachIndexed { i, k ->
            val cand = Piece(p.type, to, p.x + k[0], p.y + k[1])
            if (canPlace(board, cand)) return cand to i
        }
        return null
    }

    fun tryShift(board: IntArray, p: Piece, dx: Int): Piece? {
        val moved = p.copy(x = p.x + dx)
        return if (canPlace(board, moved)) moved else null
    }

    fun dropDistance(board: IntArray, p: Piece): Int {
        var rows = 0
        while (canPlace(board, p.type, p.rot, p.x, p.y - rows - 1)) rows++
        return rows
    }

    private fun placeCells(board: IntArray, p: Piece): IntArray {
        val out = board.copyOf()
        for (c in p.cells()) out[c[1] * WIDTH + c[0]] = p.type.code
        return out
    }

    private fun isRowFull(board: IntArray, y: Int): Boolean {
        for (x in 0 until WIDTH) if (board[y * WIDTH + x] == 0) return false
        return true
    }

    fun removeRows(board: IntArray, rows: Collection<Int>): IntArray {
        val out = IntArray(WIDTH * HEIGHT)
        var dst = 0
        for (y in 0 until HEIGHT) {
            if (y in rows) continue
            System.arraycopy(board, y * WIDTH, out, dst * WIDTH, WIDTH)
            dst++
        }
        return out
    }

    // ------------------------------------------------------------------ game flow

    fun newGame(config: Config, board: IntArray = emptyBoard()): State =
        spawn(State(config, board.copyOf(), null))

    /** A state for a position seen on the phone: [active] already spawned, with no gravity applied. */
    fun observed(config: Config, board: IntArray, active: Piece, hold: PieceType?, holdUsed: Boolean = false,
                 backToBack: Boolean = false, combo: Int = -1, zenClears: Int = 0) =
        State(config, board.copyOf(), active, nextIndex = 1, hold = hold, holdUsed = holdUsed,
            backToBack = backToBack, combo = combo, zenClears = zenClears)

    private fun spawn(state: State): State {
        var s = state
        var attempts = 0
        while (true) {
            val t = s.config.queue.at(s.nextIndex) ?: return s.copy(active = null)
            s = s.copy(nextIndex = s.nextIndex + 1)
            val base = Piece(t, 0, t.spawnX, t.spawnY)
            if (canPlace(s.board, base)) return placeNewPiece(s, base)
            attempts++
            if (s.config.mode == Mode.ZEN && attempts <= 4) {
                s = clearBottomRowsForZen(s).let { it.copy(nextIndex = it.nextIndex - 1) }
                continue
            }
            return s.copy(active = null, outcome = OUTCOME_BLOCK_OUT)
        }
    }

    private fun placeNewPiece(state: State, base: Piece): State {
        // No buffered rotation or hold in step mode; just the drop by one row (spec §2).
        val lower = base.copy(y = base.y - 1)
        val p = if (canPlace(state.board, lower)) lower else base
        return state.copy(active = p, lastWasRotation = false, lastKick = -1)
    }

    private fun holdPiece(state: State, current: Piece): State {
        val previous = state.hold
        val s0 = state.copy(hold = current.type, holdUsed = true, active = null)
        if (previous == null) return spawn(s0)
        val base = Piece(previous, 0, previous.spawnX, previous.spawnY)
        if (!canPlace(s0.board, base)) return s0.copy(outcome = OUTCOME_BLOCK_OUT)
        return placeNewPiece(s0, base)
    }

    /** Hold now (step mode), or null if hold is not allowed here. */
    fun holdNow(state: State): State? {
        val piece = state.active ?: return null
        if (!state.config.allowHold || state.holdUsed) return null
        return holdPiece(state.copy(active = null), piece)
    }

    fun rotateStep(state: State, direction: Int): State? {
        val (moved, kick) = tryRotate(state.board, state.active ?: return null, direction) ?: return null
        return state.copy(active = moved, lastWasRotation = true, lastKick = kick)
    }

    fun shiftStep(state: State, dx: Int): State? {
        val moved = tryShift(state.board, state.active ?: return null, dx) ?: return null
        return state.copy(active = moved, lastWasRotation = false, lastKick = -1)
    }

    fun downStep(state: State): State? {
        val p = state.active ?: return null
        val moved = p.copy(y = p.y - 1)
        if (!canPlace(state.board, moved)) return null
        return state.copy(active = moved, lastWasRotation = false, lastKick = -1)
    }

    fun hardDrop(state: State): State {
        val p = state.active ?: return state
        val rows = dropDistance(state.board, p)
        if (rows == 0) return state
        return state.copy(active = p.copy(y = p.y - rows), lastWasRotation = false, lastKick = -1)
    }

    /** Lock the active piece and spawn the next one without ARE (Engine.lockAndSpawn). */
    fun lockAndSpawn(state: State): State {
        val locked = lockPiece(state)
        return if (locked.outcome != OUTCOME_PLAYING) locked else spawn(locked)
    }

    private fun lockPiece(state: State): State {
        val piece = state.active ?: return state
        val level = state.level
        val spin = detectSpin(state.board, piece, state.lastWasRotation, state.lastKick)
        var board = placeCells(state.board, piece)
        val topReached = piece.cells().all { it[1] >= VISIBLE }
        val clearRows = (0 until HEIGHT).filter { isRowFull(board, it) }
        val n = clearRows.size
        if (n > 0) board = removeRows(board, clearRows)

        val wasB2b = state.backToBack
        val difficult = n == 4 || (spin != Spin.NONE && n > 0)
        var points = if (spin != Spin.NONE || n > 0) actionPoints(spin, n, level).toLong() else 0L
        if (difficult && wasB2b && points > 0) points = points * 3 / 2
        val newCombo = if (n > 0) state.combo + 1 else -1
        val newStreak = if (n > 0) state.streak + 1 else 0
        if (n > 0 && newCombo >= 1) points += 50L * newCombo * level
        val newB2b = if (n == 0) wasB2b else difficult
        val perfect = n > 0 && board.all { it == 0 }
        if (perfect) points += PERFECT_POINTS[(n - 1).coerceIn(0, 3)].toLong() * level + (if (n == 4 && wasB2b) 3200 else 0)

        var s = state.copy(
            board = board, active = null, lastWasRotation = false, lastKick = -1, holdUsed = false,
            combo = newCombo, streak = newStreak, maxStreak = maxOf(state.maxStreak, newStreak),
            backToBack = newB2b, score = state.score + points, lines = state.lines + n, pieces = state.pieces + 1,
            quads = state.quads + (if (n == 4) 1 else 0),
            tspins = state.tspins + (if (spin == Spin.FULL && n > 0) 1 else 0),
            perfectClears = state.perfectClears + (if (perfect) 1 else 0),
        )
        if (state.config.mode == Mode.ZEN) {
            if (topReached) s = clearBottomRowsForZen(s)
            return s
        }
        return if (topReached) s.copy(outcome = OUTCOME_LOCK_OUT) else s
    }

    private fun clearBottomRowsForZen(s: State) =
        s.copy(board = removeRows(s.board, (0 until ZEN_CLEAR_ROWS).toList()), zenClears = s.zenClears + 1)

    private fun actionPoints(spin: Spin, n: Int, level: Int): Int = level * when (spin) {
        Spin.NONE -> LINE_POINTS[n.coerceIn(0, 4)]
        Spin.FULL -> if (n >= 4) 800 else SPIN_FULL_POINTS[n.coerceIn(0, 3)]
        Spin.MINI -> SPIN_MINI_POINTS[n.coerceIn(0, 2)]
    }

    fun detectSpin(board: IntArray, piece: Piece, lastWasRotation: Boolean, lastKick: Int): Spin {
        if (piece.type != PieceType.T || !lastWasRotation) return Spin.NONE
        val cx = piece.x + 1
        val cy = piece.y + 1
        fun occupied(x: Int, y: Int) = x < 0 || x >= WIDTH || y < 0 || (y < HEIGHT && board[y * WIDTH + x] != 0)
        val corners = listOf(cx - 1 to cy - 1, cx + 1 to cy - 1, cx - 1 to cy + 1, cx + 1 to cy + 1)
        if (corners.count { occupied(it.first, it.second) } < 3) return Spin.NONE
        val front = when (piece.rot and 3) {
            0 -> listOf(cx - 1 to cy + 1, cx + 1 to cy + 1)
            1 -> listOf(cx + 1 to cy - 1, cx + 1 to cy + 1)
            2 -> listOf(cx - 1 to cy - 1, cx + 1 to cy - 1)
            else -> listOf(cx - 1 to cy - 1, cx - 1 to cy + 1)
        }
        if (front.count { occupied(it.first, it.second) } == 2) return Spin.FULL
        return if (lastKick == 4) Spin.FULL else Spin.MINI
    }
}
