package dev.blocknightagent.agent

import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.view.WindowManager
import dev.blocknightagent.core.Frame
import java.nio.ByteOrder

/**
 * Live frames from Android's screen-recording API (MediaProjection) into an ImageReader: a new frame each
 * time the screen changes, with no rate limit, instead of AccessibilityService.takeScreenshot's ~3 per second.
 * Needs the person's consent each time it starts (the system dialog), and shows the recording indicator.
 */
class ScreenRecorder(private val context: Context, private val log: AppLog, private val onStopped: () -> Unit) {
    private val thread = HandlerThread("recorder").apply { start() }
    private val handler = Handler(thread.looper)
    private var projection: MediaProjection? = null
    private var display: VirtualDisplay? = null
    private var reader: ImageReader? = null
    private var pixels = IntArray(0)
    private var lastW = 0
    private var lastH = 0
    private var lastT = Long.MIN_VALUE
    @Volatile private var arrivedAt = Long.MIN_VALUE

    val active get() = reader != null

    /** Start from the consent dialog's result. The caller must already be a mediaProjection foreground service. */
    fun start(resultCode: Int, data: Intent) {
        stop()
        val mpm = context.getSystemService(MediaProjectionManager::class.java)
        val p = mpm.getMediaProjection(resultCode, data) ?: run { log.warn("screen recording was not allowed"); return }
        p.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                log.info("screen recording stopped; back to screenshots")
                release()
                onStopped()
            }
        }, handler)
        val bounds = context.getSystemService(WindowManager::class.java).maximumWindowMetrics.bounds
        val w = bounds.width(); val h = bounds.height()
        val r = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 3)
        r.setOnImageAvailableListener({ arrivedAt = SystemClock.uptimeMillis() }, handler)
        display = p.createVirtualDisplay("blocknight-agent", w, h, context.resources.displayMetrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, r.surface, null, handler)
        projection = p
        reader = r
        log.info("screen recording started (${w}x$h)")
    }

    /**
     * The newest frame. The virtual display only produces a frame when the screen changes, so if none arrives
     * within [waitMs], the screen is unchanged and the last frame is returned as current.
     */
    fun latest(waitMs: Long = 60): Frame? {
        val r = reader ?: return null
        val deadline = SystemClock.uptimeMillis() + waitMs
        while (true) {
            val image = try { r.acquireLatestImage() } catch (e: Exception) { null }
            if (image != null) {
                try {
                    val plane = image.planes[0]
                    val w = image.width; val h = image.height
                    if (pixels.size != w * h) pixels = IntArray(w * h)
                    val ints = plane.buffer.order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
                    val stride = plane.rowStride / 4
                    var o = 0
                    for (y in 0 until h) {
                        var i = y * stride
                        for (x in 0 until w) {
                            val v = ints.get(i++)  // bytes R, G, B, A read little-endian: 0xAABBGGRR
                            pixels[o++] = (v and 0xff00ff00.toInt()) or ((v and 0xff) shl 16) or ((v ushr 16) and 0xff)
                        }
                    }
                    // Stamp frames with when they arrived (uptime), not image.timestamp: on the S22 that clock
                    // matched neither uptime nor boot time reliably.
                    val t = arrivedAt
                    lastW = w; lastH = h; lastT = t
                    return Frame(w, h, pixels, t)
                } finally {
                    image.close()
                }
            }
            if (SystemClock.uptimeMillis() >= deadline) {
                return if (lastW == 0) null else Frame(lastW, lastH, pixels, lastT)
            }
            Thread.sleep(2)
        }
    }

    fun stop() {
        projection?.stop()  // calls onStop -> release
        release()
    }

    private fun release() {
        display?.release(); display = null
        reader?.close(); reader = null
        lastW = 0
        projection = null
    }
}
