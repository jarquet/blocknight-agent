package dev.blocknightagent.core

/**
 * Plays Marquee Board games (ADR 0011) through the game API: one hard-drop placement per piece, chosen by
 * a Marquee Board model. No planning ahead: at Marquee Board's speeds a search has the whole fall.
 */
class MarqueeBoardAgent(private val api: GameApi, private val log: AgentLog, val stats: Stats) {
    @Volatile var chooser: MarqueeBoard.Chooser? = null
    private var lastSeq = -1L
    private var lastHeard = 0L
    private var actedOnPieces = -1
    /** Told how long each move took (ns): the service reports it to Android's performance hints. */
    var onWork: (Long) -> Unit = {}
    private var last: MarqueeBoard.State? = null
    private var lastPath = ""
    private var endLogged = -1L
    private var lastCells: List<IntArray> = emptyList()
    private var bandRight = 0L
    private var bandCells = 0L

    /**
     * When the game has scrolled since our last move, scores the 7 rows that went: the share of letter-band
     * cells that were right (filled where the message wants a cell, empty where it wants a gap), as the
     * trainer's val_band does.
     */
    private fun noteScroll(m: MarqueeBoard.State, spec: MarqueeBoard.Spec) {
        val prev = last ?: return
        if (m.zenClears < prev.zenClears) { bandRight = 0; bandCells = 0 }  // a new game
        if (m.zenClears <= prev.zenClears) return
        val placed = lastCells.map { it[1] * MarqueeBoard.W + it[0] }.toSet()
        var right = 0
        var cells = 0
        for (y in 0 until MarqueeBoard.CLEAR_ROWS) for (x in spec.bandStart until spec.bandEnd) {
            val i = y * MarqueeBoard.W + x
            if ((prev.board[i] || i in placed) == spec.want(prev.zenClears, x, y)) right++
            cells++
        }
        bandRight += right
        bandCells += cells
        // The rows as built, for checking the message: tape row, then each row's band cells (# filled).
        val built = (0 until MarqueeBoard.CLEAR_ROWS).joinToString("/") { y ->
            String(CharArray(spec.bandEnd - spec.bandStart) { k ->
                val i = y * MarqueeBoard.W + spec.bandStart + k
                if (prev.board[i] || i in placed) '#' else '.'
            })
        }
        log.info("Marquee Board rows ${MarqueeBoard.CLEAR_ROWS * prev.zenClears}: $built")
        log.info("Marquee Board scroll ${m.zenClears}: ${right}/$cells band cells right, " +
            "${"%.3f".format(bandRight.toDouble() / bandCells)} this game")
    }

    /** Logs how a Marquee Board game ended, with the last position the agent played from. */
    fun noteEnd(s: ApiState) {
        if (s.mode != "MARQUEE" || s.outcome == null || endLogged == s.seq) return
        endLogged = s.seq
        val m = last
        val top = if (m == null) "" else (52 downTo 0).joinToString("\n") { y ->
            String(CharArray(MarqueeBoard.W) { x -> if (m.board[y * MarqueeBoard.W + x]) '#' else '.' })
        }
        log.info("Marquee Board game over: ${s.outcome} after ${s.pieces} pieces, ${s.zenClears} scrolls; last piece " +
            "${m?.let { MarqueeBoard.NAMES[it.piece] }} at ${m?.x},${m?.y} hold ${m?.hold} path $lastPath\n$top")
    }

    /** One state from the game; false when there is nothing to play (not Marquee Board, or no model for it). */
    fun step(): Boolean {
        val c = chooser ?: return false
        val s = api.await(lastSeq, 250) ?: return api.connected && System.currentTimeMillis() - lastHeard < 3000
        lastSeq = s.seq
        lastHeard = System.currentTimeMillis()
        val m = s.marquee ?: return false
        if (s.phase != "PLAYING") return false
        if (s.holdUsed || m.piece < 0 || s.pieces == actedOnPieces) return true  // between pieces, or answered
        noteScroll(m, c.spec)
        val t = System.nanoTime()
        val a = c.choose(m) ?: return true
        api.send(s.seq, ApiAgent.commands(a.path))
        last = m
        lastPath = a.path
        lastCells = a.cells
        actedOnPieces = s.pieces
        val ms = (System.nanoTime() - t) / 1_000_000
        stats.pieces++
        stats.decisionMs += ms
        stats.maxMoveMs = maxOf(stats.maxMoveMs, ms)
        onWork(System.nanoTime() - t)
        if (stats.pieces % 50 == 0L) log.info("Marquee Board move: ${c.lastCount} placements, $ms ms (model ${c.lastModelMs.toLong()} ms)")
        return true
    }
}
