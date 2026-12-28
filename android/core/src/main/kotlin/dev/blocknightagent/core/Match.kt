package dev.blocknightagent.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Player vs Adversary (ADR 0013): one network sets the odds of the next piece, the other places the pieces, without Hold.
 * The game is the referee: it draws the piece from the odds, keeps the queue and the history, and sets the dial.
 * A port of train/adversary (win.py, model.py); testdata/vectors/match_turns.json is the contract.
 */
object Match {
    const val SHAPES = 7
    const val WINDOW = 280
    const val PLAYER_CONTEXT = 26
    const val ADVERSARY_CONTEXT = 54
    private const val FAR = 400       // more pieces left than this look like this many
    private const val SURE = 1e6f     // the logit of a decided match

    /** The drawn pieces, as the game reports them. Shapes are 0..6 (piece code - 1); [picks] are oldest first. */
    data class History(val picks: List<Int>, val since: List<Int>, val run: Int) {
        val n get() = picks.size

    }

    /** What a match adds to [ApiState]. [openPick]: the queue position that waits for odds, or -1. */
    data class Info(
        val history: History,
        val cap: Int,
        val openPick: Int,
        val dial: Double,            // how far the odds may move from random: larger is closer to random
        val evidence: Double = 0.0,  // log10 of how much likelier the pieces are under our odds than from a random dealer
        val fallbacks: Int = 0,      // pieces the game dealt itself, because our odds came too late
    )

    /** log10 of the chance that a random dealer scores at least v on each test (export/match_chance.bin). */
    class ChanceTable(bytes: ByteArray) {
        private val first = Array(WINDOW + 1) { IntArray(SHAPES) }
        private val logs: Array<Array<FloatArray>>

        init {
            val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(b.getInt() == WINDOW) { "a chance table for another window" }
            logs = Array(WINDOW + 1) { n -> Array(SHAPES) { k ->
                first[n][k] = b.getInt()
                FloatArray(b.getInt()) { b.getFloat() }
            } }
        }

        fun log(n: Int, feature: Int, value: Int): Float {
            val i = value - first[n][feature]
            val row = logs[n][feature]
            return if (i < 0 || row.isEmpty()) 0f else row[minOf(i, row.size - 1)]
        }

        /** The seven tests of [h]: spread, most, fewest, S and Z, repeats, run, wait. */
        fun each(h: History): FloatArray {
            val c = counts(h)
            val n = h.n
            var repeats = 0
            for (i in 1 until n) if (h.picks[i] == h.picks[i - 1]) repeats++
            val f = intArrayOf(c.sumOf { it * it }, c.max(), n - c.min(), c[3] + c[4], repeats, minOf(h.run, n), minOf(h.since.max(), n))
            return FloatArray(SHAPES) { log(n, it, f[it]) }
        }
    }

    private fun counts(h: History) = IntArray(SHAPES).also { c -> for (p in h.picks) c[p]++ }

    /** Signed z of each shape / 3 and counted picks / window. The networks' ninth input, penalty pieces, is always 0 here. */
    private fun rule(h: History, out: FloatArray, at: Int) {
        val n = h.n
        val sd = sqrt(n * (1.0 / SHAPES) * (1 - 1.0 / SHAPES))
        counts(h).forEachIndexed { i, c -> out[at + i] = if (n == 0) 0f else ((c - n * (1.0 / SHAPES)) / sd / 3).toFloat() }
        out[at + 7] = n.toFloat() / WINDOW
    }

    private fun piecesLeft(left: Int) = left.coerceIn(0, FAR) / 300f

    /** Sets the odds of the next piece: board and queue as they are after a lock, [active] about to spawn. */
    class Adversary(private val model: ValueModel, private val chance: ChanceTable) {
        fun values(board: IntArray, active: PieceType, info: Info, pieces: Int): FloatArray {
            val b = FloatArray(Encoder.ROWS * Rules.WIDTH) { if (board[it] != 0) 1f else 0f }
            val c = FloatArray(ADVERSARY_CONTEXT)
            val h = info.history
            c[active.code - 1] = 1f
            c[7] = 1f  // Hold is empty
            rule(h, c, 16)
            chance.each(h).forEachIndexed { i, v -> c[25 + i] = v / 4 }
            h.picks.lastOrNull()?.let { c[39 + it] = 1f }
            for (s in 0 until SHAPES) c[46 + s] = minOf(h.since[s], 70) / 35f
            c[53] = piecesLeft(info.cap - pieces)
            return model.values(b, c, 1)
        }

        /** Chances proportional to exp(value / dial): the more a shape matters, the more they lean (train/adversary/dial.py). */
        fun odds(values: FloatArray, dial: Double): DoubleArray {
            val top = values.max()
            val w = DoubleArray(SHAPES) { exp((values[it] - top).toDouble() / dial) }
            val sum = w.sum()
            return DoubleArray(SHAPES) { w[it] / sum }
        }
    }

    /** Places the pieces, to reach the cap. */
    class Player(private val model: ValueModel) {
        data class Choice(val afterstate: Placements.Afterstate, val logit: Float, val candidates: Int)

        /** The logit of winning after each of [list]'s placements. */
        private fun score(list: List<Placements.Afterstate>, history: History, left: Int): FloatArray {
            val n = list.size
            val plane = Encoder.ROWS * Rules.WIDTH
            val boards = FloatArray(n * plane)
            val ctx = FloatArray(n * PLAYER_CONTEXT)
            val r = FloatArray(9).also { rule(history, it, 0) }
            list.forEachIndexed { i, a ->
                Encoder.board(a.state, boards, i * plane)
                Encoder.context(a.state, ctx, i * PLAYER_CONTEXT)
                r.copyInto(ctx, i * PLAYER_CONTEXT + 16)
                ctx[i * PLAYER_CONTEXT + 25] = piecesLeft(left)
            }
            val v = if (n == 0) FloatArray(0) else model.values(boards, ctx, n)
            return FloatArray(n) { if (list[it].toppedOut) -SURE else if (left <= 0) SURE else v[it] }
        }

        /** The best placement in [state]; [history] counts the piece in Next. [pieces]: placed so far. */
        fun choose(state: Rules.State, history: History, cap: Int, pieces: Int): Choice? {
            val after = Placements.afterstates(state)
            val logits = score(after, history, cap - pieces - 1)
            val best = logits.indices.maxByOrNull { logits[it] } ?: return null
            return Choice(after[best], logits[best], after.size)
        }
    }

    /** The state once [active] has spawned with [next] in Next. A match ends on a top-out, so not Zen's rules. */
    fun spawned(board: IntArray, active: PieceType, next: PieceType): Rules.State {
        val base = Rules.Piece(active, 0, active.spawnX, active.spawnY)
        val lower = base.copy(y = base.y - 1)
        return state(board, if (Rules.canPlace(board, lower)) lower else base, listOf(next))
    }

    fun state(board: IntArray, active: Rules.Piece, next: List<PieceType>) = Rules.observed(
        Rules.Config(mode = Rules.Mode.MARATHON, allowHold = false, queue = ObservedQueue(listOf(active.type) + next)), board, active, null)
}

/** Plays both sides of a match through the game's API: the odds after each lock, then the next piece's placement. */
class MatchAgent(private val api: GameApi, private val log: AgentLog, val stats: Stats,
                 private val adversary: Match.Adversary, private val player: Match.Player) {
    private class Plan(val board: IntArray, val type: PieceType, val next: PieceType, val placement: Placements.Placement)

    private var lastSeq = -1L
    private var lastHeard = 0L
    private var actedOnPieces = -1
    private var picked = -1
    private var plan: Plan? = null
    private var expected: IntArray? = null
    private var endLogged = false
    private var moves = 0
    private var planned = 0
    private var mismatches = 0
    private var pickMs = 0.0
    private var maxPickMs = 0.0
    private var moveMs = 0.0
    private var planMs = 0.0
    private var maxPlanMs = 0.0
    private var answers = 0       // the game's own timing: from showing a piece to receiving our move
    private var answerTicks = 0L
    private var maxAnswerTicks = 0L
    private var maxFallen = 0
    private var timed = 0L

    private fun same(a: IntArray, b: IntArray) = (0 until 20 * Rules.WIDTH).all { (a[it] != 0) == (b[it] != 0) }

    /** One state from the game; false when no match is in play. */
    fun step(): Boolean {
        val s = api.await(lastSeq, 250) ?: return api.connected && System.currentTimeMillis() - lastHeard < 3000
        if (s.seq < lastSeq) {  // the game was restarted, and may have resumed from before our last pick or move
            actedOnPieces = -1; picked = -1; plan = null; expected = null
        }
        lastSeq = s.seq
        lastHeard = System.currentTimeMillis()
        val m = s.match ?: return false
        if (s.phase != "PLAYING") return false
        if (s.pieces < actedOnPieces || endLogged) {  // another match
            actedOnPieces = -1; picked = -1; plan = null; expected = null; endLogged = false
            moves = 0; planned = 0; mismatches = 0; pickMs = 0.0; maxPickMs = 0.0; moveMs = 0.0
            planMs = 0.0; maxPlanMs = 0.0; answers = 0; answerTicks = 0; maxAnswerTicks = 0; maxFallen = 0
        }
        s.timing?.takeIf { it.answeredAt != timed && s.pieces > 1 }?.let { t ->
            timed = t.answeredAt
            answers++
            answerTicks += t.answerTicks
            maxAnswerTicks = maxOf(maxAnswerTicks, t.answerTicks)
            maxFallen = maxOf(maxFallen, t.publishedY - t.answeredY)
        }
        if (s.active == null) {
            if (m.openPick >= 0) { if (m.openPick != picked) pick(s, m) } else plan(s, m)
        } else if (s.pieces != actedOnPieces) {
            place(s, m, s.active)
        }
        return true
    }

    private fun pick(s: ApiState, m: Match.Info) {
        val active = s.next.firstOrNull() ?: return
        val t = System.nanoTime()
        val odds = adversary.odds(adversary.values(s.board, active, m, s.pieces), m.dial)
        api.pick(m.openPick, odds)
        picked = m.openPick
        val ms = (System.nanoTime() - t) / 1e6
        pickMs += ms
        maxPickMs = maxOf(maxPickMs, ms)
    }

    /** The game has drawn the piece, and shows it as Next: plan the move while the piece before it spawns. */
    private fun plan(s: ApiState, m: Match.Info) {
        if (s.next.size < 2) return
        val t = System.nanoTime()
        val state = Match.spawned(s.board, s.next[0], s.next[1])
        plan = if (!Rules.canPlace(s.board, state.active!!)) null else player.choose(state, m.history, m.cap, s.pieces)
            ?.let { Plan(s.board, s.next[0], s.next[1], it.afterstate.placement) }
        val ms = (System.nanoTime() - t) / 1e6
        planMs += ms
        maxPlanMs = maxOf(maxPlanMs, ms)
    }

    private fun place(s: ApiState, m: Match.Info, active: Rules.Piece) {
        val t = System.nanoTime()
        expected?.let { e -> if (!same(e, s.board)) { mismatches++; stats.mismatchedPieces++; log.warn("match: board differs from prediction at piece ${s.pieces}") } }
        val state = Match.state(s.board, active, s.next.take(1))
        val p = plan?.takeIf { it.type == active.type && it.next == s.next.firstOrNull() && same(it.board, s.board) }
        plan = null
        val ready = p?.let { Placements.replay(state, it.placement) }
        val a = ready ?: player.choose(state, m.history, m.cap, s.pieces)?.afterstate ?: return
        api.send(s.seq, ApiAgent.commands(a.placement.path))
        actedOnPieces = s.pieces
        expected = a.state.board.takeIf { !a.toppedOut }
        val ms = (System.nanoTime() - t) / 1e6
        moves++
        moveMs += ms
        if (ready != null) { planned++; stats.plannedAhead++ }
        stats.pieces++
        stats.lines += a.linesCleared
        stats.decisionMs += ms.toLong()
        stats.maxMoveMs = maxOf(stats.maxMoveMs, ms.toLong())
    }

    /** Logs how a match ended, once. */
    fun noteEnd(s: ApiState) {
        val m = s.match ?: return
        if (s.phase != "RESULT" || endLogged) return
        endLogged = true
        log.info("match over: ${if (s.pieces >= m.cap && s.outcome?.contains("Lost") != true) "the Player" else "the Adversary"} wins after " +
            "${s.pieces} of ${m.cap} pieces, ${s.lines} lines (${s.outcome}); dial ${m.dial}, evidence 10^${"%.1f".format(m.evidence)}, ${m.fallbacks} late odds; " +
            "$moves moves, $planned planned ahead, $mismatches mismatches, ${"%.1f".format(moveMs / maxOf(1, moves))} ms a move, " +
            "odds ${"%.1f".format(pickMs / maxOf(1, moves))} ms (max ${maxPickMs.toLong()}), plans ${"%.1f".format(planMs / maxOf(1, moves))} ms (max ${maxPlanMs.toLong()}); " +
            "moves reached the game after ${"%.1f".format(answerTicks.toDouble() / maxOf(1, answers))} ticks (max $maxAnswerTicks), pieces fell at most $maxFallen rows first")
    }
}
