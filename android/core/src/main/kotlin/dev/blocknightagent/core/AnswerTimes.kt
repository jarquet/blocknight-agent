package dev.blocknightagent.core

/**
 * The game's timing of each answer ([GameTiming]), summed for the periodic log: how many rows a piece had
 * already fallen when its state was published, how long until the agent's commands reached the game (and how
 * much of that was this agent), how far the piece had fallen by then, and the game's frame interval.
 */
class AnswerTimes {
    private var n = 0
    private var frame = 0.0
    private var pubRows = 0L
    private var pubRowsMax = 0
    private var answerMs = 0L
    private var answerMsMax = 0L
    private var agentMs = 0.0
    private var rows = 0L
    private var rowsMax = 0
    private var over10 = 0
    private var hops = 0
    private var delivered = 0L
    private var waited = 0L
    private var back = 0L
    private var hopMax = LongArray(3)

    /** Where an answer's time went: game -> this app, received -> started, sent -> the game had it (ms). */
    @Synchronized
    fun recordHops(delivered: Long, waited: Long, back: Long) {
        if (delivered < 0 || waited < 0 || back < 0) return
        hops++
        this.delivered += delivered; this.waited += waited; this.back += back
        hopMax[0] = maxOf(hopMax[0], delivered); hopMax[1] = maxOf(hopMax[1], waited); hopMax[2] = maxOf(hopMax[2], back)
    }

    @Synchronized
    fun record(frameMs: Double, publishedRows: Int, answeredRows: Int, answerMs: Long, agentMs: Double) {
        n++
        frame += frameMs
        pubRows += publishedRows
        pubRowsMax = maxOf(pubRowsMax, publishedRows)
        this.answerMs += answerMs
        answerMsMax = maxOf(answerMsMax, answerMs)
        this.agentMs += agentMs
        rows += answeredRows
        rowsMax = maxOf(rowsMax, answeredRows)
        if (answeredRows > 10) over10++
    }

    @Synchronized
    fun summary(): String? {
        if (n == 0) return null
        fun f(x: Double) = String.format(java.util.Locale.ROOT, "%.1f", x)
        val text = "$n pieces; frames ${f(frame / n)} ms; published at ${f(pubRows.toDouble() / n)} rows down " +
            "(max $pubRowsMax); commands arrived after ${f(answerMs.toDouble() / n)} ms (max $answerMsMax; this agent " +
            "${f(agentMs / n)}) at ${f(rows.toDouble() / n)} rows down (max $rowsMax, $over10 over 10)" +
            (if (hops > 0) "; game -> agent ${f(delivered.toDouble() / hops)} ms (max ${hopMax[0]}), waiting to start " +
                "${f(waited.toDouble() / hops)} (max ${hopMax[1]}), agent -> game ${f(back.toDouble() / hops)} (max ${hopMax[2]})" else "")
        n = 0; frame = 0.0; pubRows = 0; pubRowsMax = 0; answerMs = 0; answerMsMax = 0; agentMs = 0.0
        rows = 0; rowsMax = 0; over10 = 0
        hops = 0; delivered = 0; waited = 0; back = 0; hopMax = LongArray(3)
        return text
    }
}
