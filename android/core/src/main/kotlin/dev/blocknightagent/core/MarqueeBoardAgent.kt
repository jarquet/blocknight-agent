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
    private var lastZen = -1

    /** One state from the game; false when there is nothing to play (not Marquee Board, or no model for it). */
    fun step(): Boolean {
        val c = chooser ?: return false
        val s = api.await(lastSeq, 250) ?: return api.connected && System.currentTimeMillis() - lastHeard < 3000
        lastSeq = s.seq
        lastHeard = System.currentTimeMillis()
        val m = s.marquee ?: return false
        if (s.phase != "PLAYING") return false
        if (s.holdUsed || m.piece < 0 || s.pieces == actedOnPieces) return true  // between pieces, or answered
        val t = System.nanoTime()
        val a = c.choose(m) ?: return true
        api.send(s.seq, ApiAgent.commands(a.path))
        actedOnPieces = s.pieces
        val ms = (System.nanoTime() - t) / 1_000_000
        stats.pieces++
        stats.decisionMs += ms
        stats.maxMoveMs = maxOf(stats.maxMoveMs, ms)
        if (m.zenClears != lastZen) {
            lastZen = m.zenClears
            log.info("Marquee Board: scroll ${m.zenClears}, move in $ms ms (model ${c.lastModelMs.toLong()} ms)")
        }
        return true
    }
}
