package dev.blocknightagent.core

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Player vs Adversary (ADR 0013): one network picks the next piece, the other places it. The game is the referee: it
 * keeps the queue, the history of picks and the penalty rule, and says which picks would start a penalty.
 * A port of train/adversary (win.py, model.py); testdata/vectors/match_turns.json is the contract.
 */
object Match {
    const val SHAPES = 7
    const val WINDOW = 280
    const val PENALTY_PICKS = 3
    const val PLAYER_CONTEXT = 26
    const val ADVERSARY_CONTEXT = 54
    private const val FAR = 400       // more pieces left than this look like this many
    private const val SURE = 1e6f     // the logit of a decided match

    /** The rule's state, as the game reports it. Shapes are 0..6 (piece code - 1); [picks] are oldest first. */
    data class History(val picks: List<Int>, val since: List<Int>, val run: Int, val penaltyLeft: Int) {
        val n get() = picks.size

        /** After a pick; [starts]: the game said that this pick starts a penalty. */
        fun after(shape: Int, starts: Boolean): History {
            if (penaltyLeft > 0) return copy(penaltyLeft = penaltyLeft - 1)
            return History((picks + shape).takeLast(WINDOW), List(SHAPES) { if (it == shape) 0 else since[it] + 1 },
                if (picks.lastOrNull() == shape) run + 1 else 1, if (starts) PENALTY_PICKS else 0)
        }
    }

    /** What a match adds to [ApiState]. [openPick]: the queue position that waits for a pick, or -1. */
    data class Info(
        val history: History,
        val wouldTrigger: BooleanArray,
        val cap: Int,
        val openPick: Int,
        val filler: PieceType?,      // Next after a first hold, while Hold is empty
        val limit: Double = 0.0,
        val penalties: Int = 0,
        val fallbacks: Int = 0,      // picks the game made itself, because ours came too late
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

    /** Signed z of each shape / 3, counted picks / window, penalty pieces left / 5. */
    private fun rule(h: History, out: FloatArray, at: Int) {
        val n = h.n
        val sd = sqrt(n * (1.0 / SHAPES) * (1 - 1.0 / SHAPES))
        counts(h).forEachIndexed { i, c -> out[at + i] = if (n == 0) 0f else ((c - n * (1.0 / SHAPES)) / sd / 3).toFloat() }
        out[at + 7] = n.toFloat() / WINDOW
        out[at + 8] = h.penaltyLeft / 5f
    }

    private fun piecesLeft(left: Int) = left.coerceIn(0, FAR) / 300f

    /** Picks the next piece: board and queue as they are after a lock, [active] about to spawn. */
    class Adversary(private val model: ValueModel, private val chance: ChanceTable) {
        fun values(board: IntArray, active: PieceType, hold: PieceType?, info: Info, pieces: Int): FloatArray {
            val b = FloatArray(Encoder.ROWS * Rules.WIDTH) { if (board[it] != 0) 1f else 0f }
            val c = FloatArray(ADVERSARY_CONTEXT)
            val h = info.history
            c[active.code - 1] = 1f
            c[7 + (hold?.code ?: 0)] = 1f
            rule(h, c, 16)
            chance.each(h).forEachIndexed { i, v -> c[25 + i] = v / 4 }
            for (s in 0 until SHAPES) if (info.wouldTrigger[s]) c[32 + s] = 1f
            h.picks.lastOrNull()?.let { c[39 + it] = 1f }
            for (s in 0 until SHAPES) c[46 + s] = minOf(h.since[s], 70) / 35f
            c[53] = piecesLeft(info.cap - pieces)
            return model.values(b, c, 1)
        }

        /** The best pick that starts no penalty. The rule always leaves one. */
        fun pick(values: FloatArray, barred: BooleanArray): Int {
            val free = barred.any { !it }
            return values.indices.filter { !free || !barred[it] }.maxBy { values[it] }
        }
    }

    /** Places the pieces, to reach the cap; and picks them during a penalty. */
    class Player(private val model: ValueModel) {
        data class Choice(val afterstate: Placements.Afterstate, val logit: Float, val candidates: Int)

        /** The logit of winning after each placement of [states]; [histories] and [states] go together. */
        private fun score(states: List<Rules.State>, histories: List<History>, left: Int): List<Pair<List<Placements.Afterstate>, FloatArray>> {
            val after = states.map { Placements.afterstates(it) }
            val n = after.sumOf { it.size }
            val plane = Encoder.ROWS * Rules.WIDTH
            val boards = FloatArray(n * plane)
            val ctx = FloatArray(n * PLAYER_CONTEXT)
            var i = 0
            after.forEachIndexed { g, list ->
                val r = FloatArray(9).also { rule(histories[g], it, 0) }
                for (a in list) {
                    Encoder.board(a.state, boards, i * plane)
                    Encoder.context(a.state, ctx, i * PLAYER_CONTEXT)
                    r.copyInto(ctx, i * PLAYER_CONTEXT + 16)
                    ctx[i * PLAYER_CONTEXT + 25] = piecesLeft(left)
                    i++
                }
            }
            val v = if (n == 0) FloatArray(0) else model.values(boards, ctx, n)
            i = 0
            return after.map { list ->
                list to FloatArray(list.size) { k ->
                    val x = v[i++]
                    if (list[k].toppedOut) -SURE else if (left <= 0) SURE else x
                }
            }
        }

        /** The best placement in [state], with [history] counting the piece in Next. [pieces]: placed so far. */
        fun choose(state: Rules.State, history: History, cap: Int, pieces: Int): Choice? {
            val (after, logits) = score(listOf(state), listOf(history), cap - pieces - 1)[0]
            val best = logits.indices.maxByOrNull { logits[it] } ?: return null
            return Choice(after[best], logits[best], after.size)
        }

        /** In a penalty: the best placement's logit if each shape were Next. */
        fun penaltyValues(states: (PieceType) -> Rules.State, before: History, cap: Int, pieces: Int): FloatArray {
            val h = before.copy(penaltyLeft = maxOf(0, before.penaltyLeft - 1))
            return score(PieceType.entries.map(states), List(SHAPES) { h }, cap - pieces - 1)
                .map { (_, logits) -> logits.maxOrNull() ?: (-2 * SURE) }.toFloatArray()
        }
    }

    /** The state once [active] has spawned with [next] in Next. A match ends on a top-out, so not Zen's rules. */
    fun spawned(board: IntArray, active: PieceType, hold: PieceType?, next: PieceType, filler: PieceType?): Rules.State {
        val base = Rules.Piece(active, 0, active.spawnX, active.spawnY)
        val lower = base.copy(y = base.y - 1)
        return state(board, if (Rules.canPlace(board, lower)) lower else base, hold, false, listOfNotNull(next, filler))
    }

    fun state(board: IntArray, active: Rules.Piece, hold: PieceType?, holdUsed: Boolean, next: List<PieceType>) =
        Rules.observed(Rules.Config(mode = Rules.Mode.MARATHON, queue = ObservedQueue(listOf(active.type) + next)), board, active, hold, holdUsed)
}

/** Plays both sides of a match through the game's API: a pick after each lock, then the next piece's placement. */
class MatchAgent(private val api: GameApi, private val log: AgentLog, val stats: Stats,
                 private val adversary: Match.Adversary, private val player: Match.Player) {
    private class Plan(val board: IntArray, val type: PieceType, val hold: PieceType?, val next: PieceType,
                       val history: Match.History, val placement: Placements.Placement)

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
        }
        if (s.active == null) {
            if (m.openPick >= 0 && m.openPick != picked) pick(s, m)
        } else if (s.pieces != actedOnPieces) {
            place(s, m, s.active)
        }
        return true
    }

    private fun pick(s: ApiState, m: Match.Info) {
        val active = s.next.firstOrNull() ?: return
        val t = System.nanoTime()
        val byPlayer = m.history.penaltyLeft > 0
        val shape = if (byPlayer) {
            val v = player.penaltyValues({ Match.spawned(s.board, active, s.hold, it, m.filler) }, m.history, m.cap, s.pieces)
            v.indices.maxBy { v[it] }
        } else adversary.pick(adversary.values(s.board, active, s.hold, m, s.pieces), m.wouldTrigger)
        val type = PieceType.entries[shape]
        api.pick(m.openPick, type.name)
        picked = m.openPick
        val ms = (System.nanoTime() - t) / 1e6
        pickMs += ms
        maxPickMs = maxOf(maxPickMs, ms)
        if (byPlayer) log.info("match: the Player picks $type (${m.history.penaltyLeft} left)")
        // The Player may know Next as soon as it is dealt: plan its move while the piece spawns.
        val h = m.history.after(shape, m.wouldTrigger[shape])
        val state = Match.spawned(s.board, active, s.hold, type, m.filler)
        plan = if (!Rules.canPlace(s.board, state.active!!)) null else player.choose(state, h, m.cap, s.pieces)
            ?.let { Plan(s.board, active, s.hold, type, h, it.afterstate.placement) }
    }

    private fun place(s: ApiState, m: Match.Info, active: Rules.Piece) {
        val t = System.nanoTime()
        expected?.let { e -> if (!same(e, s.board)) { mismatches++; stats.mismatchedPieces++; log.warn("match: board differs from prediction at piece ${s.pieces}") } }
        val state = Match.state(s.board, active, s.hold, s.holdUsed, listOfNotNull(s.next.firstOrNull(), m.filler))
        val p = plan?.takeIf { !s.holdUsed && it.type == active.type && it.hold == s.hold && it.next == s.next.firstOrNull() &&
            it.history == m.history && same(it.board, s.board) }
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
            "${s.pieces} of ${m.cap} pieces, ${s.lines} lines (${s.outcome}); threshold ${m.limit}, ${m.penalties} penalties, ${m.fallbacks} late picks; " +
            "$moves moves, $planned planned ahead, $mismatches mismatches, ${"%.1f".format(moveMs / maxOf(1, moves))} ms a move, " +
            "picks ${"%.1f".format(pickMs / maxOf(1, moves))} ms (max ${maxPickMs.toLong()})")
    }
}
