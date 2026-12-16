package dev.tetrismachine.agent

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.SystemClock
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import dev.tetrismachine.core.Agent
import dev.tetrismachine.core.Device
import dev.tetrismachine.core.Frame
import dev.tetrismachine.core.Node
import dev.tetrismachine.core.OnnxValueModel
import dev.tetrismachine.core.Policy
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Runs the agent while the service is enabled and the "Run" switch in the app is on. The agent loop runs on
 * its own thread; screenshots and gestures are requested from it and awaited with latches.
 */
class AgentService : AccessibilityService(), Device {
    override val gamePackage = GAME_PACKAGE

    @Volatile private var running = false
    private var thread: Thread? = null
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
        thread = Thread({ loop() }, "agent").apply { start() }
    }

    fun stop() {
        running = false
        try { stopForeground(STOP_FOREGROUND_REMOVE) } catch (_: Exception) {}
        thread?.interrupt()
        thread = null
    }

    /** A foreground service is never frozen or idled by the system while it plays. */
    private fun action(name: String, code: Int) = android.app.PendingIntent.getBroadcast(this, code,
        android.content.Intent(name).setPackage(packageName), android.app.PendingIntent.FLAG_IMMUTABLE)

    private fun goForeground() {
        try {
            val nm = getSystemService(android.app.NotificationManager::class.java)
            nm.createNotificationChannel(android.app.NotificationChannel(
                CHANNEL, "Agent running", android.app.NotificationManager.IMPORTANCE_LOW))
            val open = android.app.PendingIntent.getActivity(this, 0,
                android.content.Intent(this, MainActivity::class.java), android.app.PendingIntent.FLAG_IMMUTABLE)
            val n = android.app.Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentTitle("Tetris Agent is playing")
                .setContentText("Leave the game any time: the agent waits until you come back.")
                .setContentIntent(open)
                .addAction(android.app.Notification.Action.Builder(null, "Stop", action(ACTION_STOP, 1)).build())
                .addAction(android.app.Notification.Action.Builder(null, "Stop and go home", action(ACTION_STOP_HOME, 2)).build())
                .setOngoing(true)
                .build()
            startForeground(NOTIFICATION_ID, n, android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            log.info("running as a foreground service")
        } catch (e: Exception) {
            log.warn("could not run as a foreground service: $e")
        }
    }

    private fun loop() {
        val model = try {
            OnnxValueModel(assets.open(MODEL_ASSET).use { it.readBytes() }, threads = 2)
        } catch (e: Exception) {
            log.warn("could not load the model: $e"); running = false; return
        }
        val agent = Agent(this, Policy(model), log,
            calibration = Prefs.calibration(this),
            onCalibrated = { Prefs.saveCalibration(this, it) },
            stats = log.loadStats())
        log.info("agent started")
        var lastStats = 0L
        try {
            while (running && agent.phase != Agent.Phase.STOPPED) {
                agent.step()
                if (now() - lastStats > 30_000) {
                    log.saveStats(agent.stats, agent.phase.name)
                    val rt = Runtime.getRuntime()
                    log.info("pieces ${agent.stats.pieces}, lines ${agent.stats.lines}, heap ${(rt.totalMemory() - rt.freeMemory()) shr 20} MB")
                    lastStats = now()
                }
            }
        } catch (_: InterruptedException) {
        } catch (e: Throwable) {
            log.warn("agent crashed: ${e.stackTraceToString()}")
        } finally {
            log.saveStats(agent.stats, agent.phase.name)
            model.close()
            log.info("agent stopped (${agent.phase})")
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

    override fun screenshot(): Frame? {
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
    override fun now(): Long = SystemClock.elapsedRealtime()

    companion object {
        const val GAME_PACKAGE = "pt.tiago.blocknight"
        const val MODEL_ASSET = "value_v1.onnx"
        private const val CHANNEL = "agent"
        const val ACTION_STOP = "dev.tetrismachine.agent.STOP"
        const val ACTION_STOP_HOME = "dev.tetrismachine.agent.STOP_HOME"
        private const val NOTIFICATION_ID = 1
        @Volatile var instance: AgentService? = null
    }
}
