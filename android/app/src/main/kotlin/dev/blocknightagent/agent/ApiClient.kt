package dev.blocknightagent.agent

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import dev.blocknightagent.core.ApiState
import dev.blocknightagent.core.GameTiming
import dev.blocknightagent.core.GameApi
import dev.blocknightagent.core.MarqueeBoard
import dev.blocknightagent.core.Match
import dev.blocknightagent.core.PieceType
import dev.blocknightagent.core.Rules

/**
 * Client for the modded game's agent API (game-mod/): binds to its AgentApiService, receives a state each
 * time a piece spawns or the phase changes, and sends commands. Bound only while the agent runs.
 */
class ApiClient(private val context: Context, private val log: AppLog) : GameApi {
    // The game's messages must not wait behind the model's threads: a high priority, as for display work.
    private val thread = HandlerThread("game-api", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val incoming = Messenger(Handler(thread.looper) { msg ->
        if (msg.what == MSG_STATE) {
            val s = parse(msg.data).copy(receivedAt = android.os.SystemClock.uptimeMillis())
            synchronized(lock) { latest = s; (lock as Object).notifyAll() }
        }
        true
    })
    private val lock = Any()
    private var latest: ApiState? = null
    @Volatile private var service: Messenger? = null
    private var bound = false

    override val connected get() = service != null

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val m = Messenger(binder)
            service = m
            try {
                m.send(Message.obtain(null, MSG_REGISTER).apply { replyTo = incoming })
                log.info("connected to the game API")
            } catch (e: Exception) { log.warn("game API register failed: $e") }
        }
        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            log.info("game API disconnected")
        }
        // A force-stopped or reinstalled game ends the binding for good: Android will not reconnect it,
        // so bind again (the game's service starts with the game's next launch).
        override fun onBindingDied(name: ComponentName?) {
            log.info("game API binding died; binding again")
            unbind()
            bind()
        }
    }

    /** Bind if the modded game is installed; false if it is not. */
    fun bind(): Boolean {
        if (bound) return true
        val intent = Intent().setComponent(ComponentName(API_PACKAGE, "pt.tiago.blocknight.agentapi.AgentApiService"))
        bound = try { context.bindService(intent, connection, Context.BIND_AUTO_CREATE) } catch (e: SecurityException) {
            log.warn("game API: not allowed to bind ($e)"); false
        }
        if (!bound) try { context.unbindService(connection) } catch (_: Exception) {}
        return bound
    }

    fun unbind() {
        if (bound) try { context.unbindService(connection) } catch (_: Exception) {}
        bound = false
        service = null
    }

    override fun await(afterSeq: Long, timeoutMs: Long): ApiState? {
        val deadline = System.currentTimeMillis() + timeoutMs
        synchronized(lock) {
            while (true) {
                val s = latest
                // A different seq is news: newer, or lower because the game restarted and counts from 0 again.
                if (s != null && s.seq != afterSeq) return s
                val left = deadline - System.currentTimeMillis()
                if (left <= 0) return null
                (lock as Object).wait(left)
            }
        }
    }

    /** The newest state, if any (for deciding which agent drives). */
    fun peek(): ApiState? = synchronized(lock) { latest }

    override fun send(seq: Long, commands: List<String>) {
        val m = service ?: return
        val msg = Message.obtain(null, MSG_COMMANDS)
        msg.data = Bundle().apply { putLong("seq", seq); putStringArray("commands", commands.toTypedArray()) }
        try { m.send(msg) } catch (e: Exception) { log.warn("game API send failed: $e") }
    }

    override fun pick(position: Int, shape: String) {
        val m = service ?: return
        val msg = Message.obtain(null, MSG_PICK)
        msg.data = Bundle().apply { putInt("position", position); putString("shape", shape) }
        try { m.send(msg) } catch (e: Exception) { log.warn("game API pick failed: $e") }
    }

    private fun parseMatch(b: Bundle): Match.Info? {
        val picks = b.getIntArray("picks") ?: return null
        return Match.Info(
            history = Match.History(picks.toList(), b.getIntArray("since")!!.toList(), b.getInt("run"), b.getInt("penaltyLeft")),
            wouldTrigger = b.getBooleanArray("wouldTrigger")!!,
            cap = b.getInt("cap"),
            openPick = b.getInt("openPick", -1),
            filler = b.getString("filler")?.let { PieceType.valueOf(it) },
            limit = b.getDouble("limit"),
            penalties = b.getInt("penalties"),
            fallbacks = b.getInt("fallbacks"),
        )
    }

    private fun parse(b: Bundle): ApiState {
        if (b.getString("mode") == "MARQUEE") {
            // Marquee Board: a 20 x 80 board and twelve pieces, played by MarqueeBoardAgent.
            val raw = b.getIntArray("board") ?: IntArray(MarqueeBoard.W * MarqueeBoard.H)
            val pos = b.getIntArray("activePos")
            val active = b.getString("active")
            val marquee = if (raw.size == MarqueeBoard.W * MarqueeBoard.H && active != null && pos != null) MarqueeBoard.State(
                board = BooleanArray(raw.size) { raw[it] != 0 },
                piece = MarqueeBoard.pieceIndex(active), x = pos[1], y = pos[2],
                hold = b.getString("hold")?.let { MarqueeBoard.pieceIndex(it) } ?: MarqueeBoard.HOLD_EMPTY,
                holdUsed = b.getBoolean("holdUsed"),
                queue = (b.getStringArray("next") ?: emptyArray()).map { MarqueeBoard.pieceIndex(it) },
                zenClears = b.getInt("zenClears"),
            ) else null
            return ApiState(seq = b.getLong("seq"), phase = b.getString("phase") ?: "", mode = "MARQUEE",
                level = b.getInt("speed"), board = IntArray(Rules.WIDTH * Rules.HEIGHT), active = null, hold = null,
                holdUsed = b.getBoolean("holdUsed"), next = emptyList(), pieces = b.getInt("pieces"),
                lines = b.getInt("lines"), zenClears = b.getInt("zenClears"), marquee = marquee,
                outcome = b.getString("outcome"))
        }
        val pos = b.getIntArray("activePos")
        val active = b.getString("active")?.let { t -> pos?.let { Rules.Piece(PieceType.valueOf(t), it[0], it[1], it[2]) } }
        val board = b.getIntArray("board") ?: IntArray(Rules.WIDTH * Rules.HEIGHT)
        for (i in board.indices) if (board[i] > 7) board[i] = 8  // garbage and special cells: just filled
        return ApiState(
            seq = b.getLong("seq"),
            phase = b.getString("phase") ?: "",
            mode = b.getString("mode") ?: "",
            level = b.getInt("speed"),
            backToBack = if (b.containsKey("b2b")) b.getBoolean("b2b") else null,
            combo = if (b.containsKey("combo")) b.getInt("combo") else null,
            board = board,
            active = active,
            hold = b.getString("hold")?.let { PieceType.valueOf(it) },
            holdUsed = b.getBoolean("holdUsed"),
            next = (b.getStringArray("next") ?: emptyArray()).map { PieceType.valueOf(it) },
            pieces = b.getInt("pieces"),
            lines = b.getInt("lines"),
            zenClears = b.getInt("zenClears"),
            timing = if (b.containsKey("lastAnswerMs")) GameTiming(b.getDouble("frameMs"), b.getLong("lastAnswerMs"),
                b.getLong("lastAnswerTicks"), b.getInt("lastPublishedY"), b.getInt("lastAnsweredY"),
                b.getLong("lastAnswerAt", 0)) else null,
            publishedAt = b.getLong("publishedAt", 0),
            outcome = b.getString("outcome"),
            match = parseMatch(b),
        )
    }

    companion object {
        const val API_PACKAGE = "pt.tiago.blocknight.api"
        private const val MSG_REGISTER = 1
        private const val MSG_COMMANDS = 2
        private const val MSG_STATE = 3
        private const val MSG_PICK = 4
    }
}
