package dev.blocknightagent.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.SystemClock
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import dev.blocknightagent.core.Agent
import dev.blocknightagent.core.ApiAgent
import dev.blocknightagent.core.Device
import dev.blocknightagent.core.Frame
import dev.blocknightagent.core.MarqueeBoard
import dev.blocknightagent.core.MarqueeBoardAgent
import dev.blocknightagent.core.Match
import dev.blocknightagent.core.MatchAgent
import dev.blocknightagent.core.Node
import dev.blocknightagent.core.OnnxValueModel
import dev.blocknightagent.core.Policy
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Runs the agent while the service is enabled and the "Run" switch in the app is on. The agent loop runs on
 * its own thread; screenshots and gestures are requested from it and awaited with latches.
 */
class AgentService : AccessibilityService(), Device {
    /** Either build of the game: the F-Droid one, or the modded one with the agent API (game-mod/). */
    override val gamePackage get() =
        if (foregroundPackage() == ApiClient.API_PACKAGE) ApiClient.API_PACKAGE else GAME_PACKAGE

    @Volatile private var running = false
    val isRunning get() = running
    private var recorder: ScreenRecorder? = null
    override val liveFrames get() = recorder?.active == true
    @Volatile private var thread: Thread? = null
    private lateinit var log: AppLog

    /** The notification's buttons. */
    private val actions = object : android.content.BroadcastReceiver() {
        override fun onReceive(c: android.content.Context, intent: android.content.Intent) {
            Prefs.setRunEnabled(this@AgentService, false)
            stop()
            log.info("stopped from the notification")
            if (intent.action == ACTION_STOP_HOME) performGlobalAction(GLOBAL_ACTION_HOME)
        }
    }

    override fun onServiceConnected() {
        log = AppLog(this)
        instance = this
        recorder = ScreenRecorder(this, log) { if (running) goForeground() }
        registerReceiver(actions, android.content.IntentFilter().apply { addAction(ACTION_STOP); addAction(ACTION_STOP_HOME) },
            RECEIVER_NOT_EXPORTED)
        log.info("service connected")
        if (Prefs.runEnabled(this)) start()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {}
    override fun onInterrupt() {}

    override fun onDestroy() {
        stop()
        try { unregisterReceiver(actions) } catch (_: Exception) {}
        instance = null
        super.onDestroy()
    }

    fun start() {
        if (running) return
        running = true
        goForeground()
        thread = Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)  // ahead of background work
            loop()
        }, "agent").apply { start() }
    }

    fun stop() {
        running = false
        recorder?.stop()
        try { stopForeground(STOP_FOREGROUND_REMOVE) } catch (_: Exception) {}
        thread?.interrupt()
        thread = null
    }

    /** A foreground service is never frozen or idled by the system while it plays. */
    private fun action(name: String, code: Int) = android.app.PendingIntent.getBroadcast(this, code,
        android.content.Intent(name).setPackage(packageName), android.app.PendingIntent.FLAG_IMMUTABLE)

    private fun goForeground(recording: Boolean = false) {
        try {
            val nm = getSystemService(android.app.NotificationManager::class.java)
            nm.createNotificationChannel(android.app.NotificationChannel(
                CHANNEL, "Agent running", android.app.NotificationManager.IMPORTANCE_LOW))
            val open = android.app.PendingIntent.getActivity(this, 0,
                android.content.Intent(this, MainActivity::class.java), android.app.PendingIntent.FLAG_IMMUTABLE)
            val n = android.app.Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentTitle("Block Night Agent is playing")
                .setContentText("Leave the game any time: the agent waits until you come back.")
                .setContentIntent(open)
                .addAction(android.app.Notification.Action.Builder(null, "Stop", action(ACTION_STOP, 1)).build())
                .addAction(android.app.Notification.Action.Builder(null, "Stop and go home", action(ACTION_STOP_HOME, 2)).build())
                .setOngoing(true)
                .build()
            val type = android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE or
                (if (recording) android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION else 0)
            startForeground(NOTIFICATION_ID, n, type)
            log.info("running as a foreground service")
        } catch (e: Exception) {
            log.warn("could not run as a foreground service: $e")
        }
    }

    private fun loop() {
        val store = ModelStore(this)
        var modelName = store.activeName()
        var model: OnnxValueModel
        val firstPolicy = try {
            val (spec, bytes) = store.load(modelName)
            model = OnnxValueModel(bytes, threads = if (spec.marqueeBoard != null) 1 else 4, context = spec.context, planes = spec.planes, rows = spec.rows, width = spec.width)
            log.info("model ${ModelStore.describe(spec)}")
            Policy(model, spec)
        } catch (e: Exception) {
            log.warn("could not load the model $modelName: $e"); running = false; return
        }
        var modelStamp = store.stamp()
        var modelCheckedAt = 0L
        val api = ApiClient(this, log)
        val agent = Agent(this, firstPolicy, log,
            calibration = Prefs.calibration(this),
            onCalibrated = { Prefs.saveCalibration(this, it) },
            stats = log.loadStats(),
            onGameOver = { r -> if (r.mode != "Adversary" && log.addResult(r)) log.info("a top-10 score: ${r.score}") },
            // Player vs Adversary goes on match after match, to tally the wins; other games follow the app's switch.
            playAgain = { api.peek()?.mode == "ADVERSARY" || Prefs.playAgain(this) })
        val apiAgent = ApiAgent(api, agent.policy, log, agent.stats).apply { clock = { android.os.SystemClock.uptimeMillis() } }
        // Marquee Board games go to their own agent, with a Marquee Board model (ADR 0011).
        val boardAgent = MarqueeBoardAgent(api, log, agent.stats)
        boardAgent.chooser = firstPolicy.spec.marqueeBoard?.let { MarqueeBoard.Chooser(model, it) }
        // A Marquee Board move scores ~100 placements on this thread. Without a hint, a foreground service's
        // thread runs on slow, idle-clocked cores (~0.5-2 s a move); the hint asks for 100 ms.
        val hint = if (android.os.Build.VERSION.SDK_INT < 31) null else try {
            (getSystemService(PERFORMANCE_HINT_SERVICE) as android.os.PerformanceHintManager)
                .createHintSession(intArrayOf(android.os.Process.myTid()), 100_000_000L)
        } catch (e: Exception) { log.warn("no performance hint session: $e"); null }
        boardAgent.onWork = { ns -> hint?.reportActualWorkDuration(ns.coerceAtLeast(1)) }
        // Player vs Adversary matches have their own two models, whichever model is chosen (ADR 0013).
        val matchModels = ArrayList<OnnxValueModel>()
        val matchAgent = try {
            val p = OnnxValueModel(store.loadMatch("match_player"), threads = 4, context = Match.PLAYER_CONTEXT).also { matchModels += it }
            val a = OnnxValueModel(store.loadMatch("match_adversary"), threads = 1, context = Match.ADVERSARY_CONTEXT).also { matchModels += it }
            MatchAgent(api, log, agent.stats, Match.Adversary(a, Match.ChanceTable(store.matchChance())), Match.Player(p))
        } catch (e: Exception) { log.warn("no Player vs Adversary: $e"); null }
        if (api.bind()) log.info("the modded game is installed: playing through its API when it is in front")
        log.info("agent started")
        var lastStats = 0L
        val health = DeviceHealth(this, log).also { it.start() }
        var lastPieces = agent.stats.pieces
        var lastDecisionMs = agent.stats.decisionMs
        var lastSlow = agent.stats.slowMoves
        var lastLate = agent.stats.latePlans
        val apiInFront = java.util.concurrent.atomic.AtomicBoolean(false)
        var stepErrors = 0
        // Housekeeping on its own thread, off the move path: on a hot phone the foreground check alone took
        // 110+ ms, and a piece arriving meanwhile fell all that time (ADR 0009). The foreground check can
        // blink to null during animations, so it runs once a second and a null keeps the last answer.
        var throttledUntil = 0L
        val housekeeping = Thread({
            try {
                while (true) {
                    val f0 = now()
                    foregroundPackage()?.let { apiInFront.set(it == ApiClient.API_PACKAGE) }
                    // Throttling, with a minute's hold after it clears: the caps flap as the phone cools.
                    if (health.throttled()) {
                        throttledUntil = now() + 60_000
                        if (!apiAgent.throttled) { apiAgent.throttled = true; log.info("throttled: planning ahead with the quick search") }
                    } else if (apiAgent.throttled && now() > throttledUntil) {
                        apiAgent.throttled = false
                        log.info("no longer throttled: planning ahead with the full search again")
                    }
                    if (now() - f0 > 50) log.info("foreground check took ${now() - f0} ms")
                    if (now() - lastStats > 30_000) {
                        log.saveStats(agent.stats, agent.phase.name)
                        val rt = Runtime.getRuntime()
                        log.info("pieces ${agent.stats.pieces}, lines ${agent.stats.lines}, heap ${(rt.totalMemory() - rt.freeMemory()) shr 20} MB")
                        // Move times in this window beside the phone's heat, to see whether slowdowns follow throttling.
                        val s = agent.stats
                        val moves = s.pieces - lastPieces
                        if (moves > 0) log.info("moves ${moves}: avg ${(s.decisionMs - lastDecisionMs) / moves} ms, " +
                            "max ${s.maxMoveMs} ms, ${s.slowMoves - lastSlow} slow, ${s.latePlans - lastLate} plans late; " +
                            health.summary())
                        else log.info(health.summary())
                        apiAgent.searchTimes.summary()?.let { log.info("searches: $it") }
                        apiAgent.answerTimes.summary()?.let { log.info("game timing: $it") }
                        lastPieces = s.pieces; lastDecisionMs = s.decisionMs; lastSlow = s.slowMoves; lastLate = s.latePlans; s.maxMoveMs = 0
                        lastStats = now()
                    }
                    Thread.sleep(1000)
                }
            } catch (_: InterruptedException) {
            } catch (e: Exception) {
                log.warn("housekeeping stopped: $e")
            }
        }, "agent-housekeeping").apply { isDaemon = true; start() }
        var lastRoute = ""
        try {
            while (running && agent.phase != Agent.Phase.STOPPED) {
                // Through the API while the modded game is in play and in front; otherwise through the screen
                // (which also handles the result sheet, pauses and menus, for either build).
                // One bad frame must not end the session: log it, look again, and give up only on a streak.
                try {
                    val inFront = api.connected && apiInFront.get()
                    // Which agent drives, and why: logged when it changes (to see why a resumed game went unplayed).
                    val pk = api.peek()
                    val route = "connected ${api.connected}, in front ${apiInFront.get()}, api ${pk?.mode}/${pk?.phase} seq ${pk?.seq} " +
                        "pieces ${pk?.pieces}, marquee model ${boardAgent.chooser != null}"
                    if (route.substringBefore(" seq") + route.substringAfter("pieces ").substringAfter(" ") != lastRoute) {
                        lastRoute = route.substringBefore(" seq") + route.substringAfter("pieces ").substringAfter(" ")
                        log.info("route: $route")
                    }
                    val match = if (inFront) pk?.takeIf { it.mode == "ADVERSARY" } else null
                    if (match != null) matchAgent?.noteEnd(match)
                    if (match != null && match.phase == "PLAYING") {
                        agent.apiInPlay()
                        agent.noteMode(ApiAgent.hudInfo(match))
                        if (matchAgent?.step() != true) sleep(100)
                    } else if (inFront && api.peek()?.mode == "MARQUEE" && api.peek()?.phase == "PLAYING") {
                        // Without a Marquee Board model chosen, leave the game to the person.
                        if (!boardAgent.step()) sleep(250)
                    } else if (boardAgent.chooser != null) {
                        api.peek()?.let { boardAgent.noteEnd(it) }
                        // A Marquee Board model plays nothing else: wait for a Marquee Board game.
                        sleep(250)
                    } else {
                        agent.maxBackoffMs = if (api.connected) 1000 else 30_000
                        val apiPhase = if (inFront) api.peek()?.phase else null
                        if (apiPhase == "PLAYING" || apiPhase == "COUNTDOWN") agent.apiInPlay()
                        // A match that began since the look above: the match agent takes it from its first piece.
                        if (inFront && api.peek()?.mode == "ADVERSARY" && apiPhase == "PLAYING") continue
                        val viaApi = apiPhase == "PLAYING" && apiAgent.step()
                        when {
                            viaApi -> api.peek()?.let { agent.noteMode(ApiAgent.hudInfo(it)) }
                            // The 3-2-1 after a resume: wait on the API, not on a screen read that cannot place it.
                            apiPhase == "COUNTDOWN" -> api.await(api.peek()?.seq ?: -1, 100)
                            else -> agent.step()
                        }
                    }
                    stepErrors = 0
                } catch (e: InterruptedException) {
                    throw e
                } catch (e: Exception) {
                    if (++stepErrors >= MAX_STEP_ERRORS) throw e
                    log.warn("step failed ($stepErrors in a row), retrying: ${e.stackTraceToString()}")
                    sleep(200)
                }
                // A different model chosen (in the app, or over adb): switch between pieces.
                if (now() - modelCheckedAt > 3000) {
                    modelCheckedAt = now()
                    if (store.stamp() != modelStamp) {
                        modelStamp = store.stamp()
                        val wanted = store.activeName()
                        if (wanted != modelName) try {
                            val (spec, bytes) = store.load(wanted)
                            val next = OnnxValueModel(bytes, threads = if (spec.marqueeBoard != null) 1 else 4, context = spec.context, planes = spec.planes, rows = spec.rows, width = spec.width)
                            val policy = Policy(next, spec)
                            agent.policy = policy
                            apiAgent.policy = policy
                            boardAgent.chooser = spec.marqueeBoard?.let { MarqueeBoard.Chooser(next, it) }
                            apiAgent.waitForPlanner()  // a plan may still be using the old model
                            model.close()
                            model = next
                            modelName = wanted
                            log.info("switched to model ${ModelStore.describe(spec)}")
                        } catch (e: Exception) {
                            log.warn("could not switch to model $wanted: $e")
                        }
                    }
                }
            }
        } catch (_: InterruptedException) {
        } catch (e: Throwable) {
            log.warn("agent crashed: ${e.stackTraceToString()}")
        } finally {
            apiAgent.close()
            housekeeping.interrupt()
            housekeeping.join(2000)
            health.stop()
            hint?.close()
            api.unbind()
            matchModels.forEach { it.close() }
            log.saveStats(agent.stats, agent.phase.name)
            model.close()
            log.info("agent stopped (${agent.phase})")
            // Only this thread's own exit resets the service: a stale "running" flag would make start() (the Run
            // switch, a reconnect) a no-op while nothing plays. A newer thread may already have replaced this one.
            if (thread === Thread.currentThread()) {
                running = false
                recorder?.stop()
                try { stopForeground(STOP_FOREGROUND_REMOVE) } catch (_: Exception) {}
                thread = null
            }
        }
    }

    // ------------------------------------------------------------------ Device

    override fun foregroundPackage(): String? = rootInActiveWindow?.packageName?.toString()

    override fun launchGame() {
        val intent = packageManager.getLaunchIntentForPackage(GAME_PACKAGE) ?: run { log.warn("game not installed"); return }
        intent.addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK)
        startActivity(intent)
    }

    override fun nodes(): List<Node> {
        val out = ArrayList<Node>()
        val root = rootInActiveWindow ?: return out
        val rect = Rect()
        fun walk(n: AccessibilityNodeInfo?, depth: Int) {
            if (n == null || depth > 40) return
            val text = n.text?.toString() ?: n.contentDescription?.toString()
            if (!text.isNullOrBlank()) {
                n.getBoundsInScreen(rect)
                out += Node(text, rect.left, rect.top, rect.right, rect.bottom)
            }
            for (i in 0 until n.childCount) walk(n.getChild(i), depth + 1)
        }
        walk(root, 0)
        return out
    }

    /** One pixel buffer, reused for every frame: the agent finishes with a frame before it asks for the next. */
    private var pixels = IntArray(0)

    /** Called with the screen-recording consent result (from MainActivity). */
    fun startRecording(resultCode: Int, data: android.content.Intent) {
        if (!running) { log.warn("switch Run on before allowing screen recording"); return }
        goForeground(recording = true)  // Android 14: be a mediaProjection foreground service first
        try { recorder?.start(resultCode, data) } catch (e: Exception) { log.warn("screen recording failed: $e"); goForeground() }
    }

    override fun screenshot(): Frame? {
        recorder?.takeIf { it.active }?.let { return it.latest() }
        val result = AtomicReference<Frame?>(null)
        val done = CountDownLatch(1)
        takeScreenshot(Display.DEFAULT_DISPLAY, mainExecutor, object : TakeScreenshotCallback {
            override fun onSuccess(shot: ScreenshotResult) {
                // Never let a frame crash the service: Android switches a crashed accessibility service off.
                var bmp: Bitmap? = null
                try {
                    val hw = Bitmap.wrapHardwareBuffer(shot.hardwareBuffer, shot.colorSpace)
                    bmp = hw?.copy(Bitmap.Config.ARGB_8888, false)
                    hw?.recycle()
                    if (bmp != null) {
                        val n = bmp.width * bmp.height
                        if (pixels.size != n) pixels = IntArray(n)
                        bmp.getPixels(pixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                        result.set(Frame(bmp.width, bmp.height, pixels))
                    }
                } catch (t: Throwable) {
                    log.warn("screenshot conversion failed: $t")
                } finally {
                    bmp?.recycle()
                    shot.hardwareBuffer.close()
                    done.countDown()
                }
            }

            override fun onFailure(errorCode: Int) {
                // ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT (3) is expected: at most one shot per ~333 ms.
                if (errorCode != ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT) log.warn("screenshot failed: $errorCode")
                done.countDown()
            }
        })
        done.await(2, TimeUnit.SECONDS)
        return result.get()
    }

    override fun tap(x: Int, y: Int, durationMs: Long): Boolean {
        val path = Path().apply { moveTo(x.toFloat(), y.toFloat()) }
        val gesture = GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(path, 0, durationMs))
            .build()
        val ok = AtomicReference(false)
        val done = CountDownLatch(1)
        val dispatched = dispatchGesture(gesture, object : GestureResultCallback() {
            override fun onCompleted(g: GestureDescription?) { ok.set(true); done.countDown() }
            override fun onCancelled(g: GestureDescription?) { done.countDown() }
        }, null)
        if (!dispatched) return false
        done.await(durationMs + 1000, TimeUnit.MILLISECONDS)
        return ok.get()
    }

    override fun sleep(ms: Long) = Thread.sleep(ms)
    override fun now(): Long = SystemClock.uptimeMillis()  // the clock screen-recording frames are stamped with

    /** All taps as one gesture: stroke i starts at i * (tap + gap). Split if longer than the system allows. */
    override fun tapSequence(points: List<Pair<Int, Int>>, tapMs: Long, gapMs: Long): Boolean {
        for (chunk in points.chunked(GestureDescription.getMaxStrokeCount())) {
            val b = GestureDescription.Builder()
            chunk.forEachIndexed { i, (x, y) ->
                val path = Path().apply { moveTo(x.toFloat(), y.toFloat()) }
                b.addStroke(GestureDescription.StrokeDescription(path, i * (tapMs + gapMs), tapMs))
            }
            val ok = AtomicReference(false)
            val done = CountDownLatch(1)
            val dispatched = dispatchGesture(b.build(), object : GestureResultCallback() {
                override fun onCompleted(g: GestureDescription?) { ok.set(true); done.countDown() }
                override fun onCancelled(g: GestureDescription?) { done.countDown() }
            }, null)
            if (!dispatched) return false
            done.await(chunk.size * (tapMs + gapMs) + 1000, TimeUnit.MILLISECONDS)
            if (!ok.get()) return false
        }
        return true
    }

    companion object {
        const val GAME_PACKAGE = "pt.tiago.blocknight"
        private const val CHANNEL = "agent"
        const val ACTION_STOP = "dev.blocknightagent.agent.STOP"
        const val ACTION_STOP_HOME = "dev.blocknightagent.agent.STOP_HOME"
        private const val NOTIFICATION_ID = 1
        private const val MAX_STEP_ERRORS = 5
        @Volatile var instance: AgentService? = null
    }
}
