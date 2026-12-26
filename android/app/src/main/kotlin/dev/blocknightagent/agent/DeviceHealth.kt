package dev.blocknightagent.agent

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import java.io.File

/**
 * Heat and CPU throttling, for the log: to tell whether a slowdown in play comes from the phone getting hot.
 * Everything here is readable by an ordinary app on the S22 (Android 14); anything that is not reads as "?".
 */
class DeviceHealth(private val context: Context, private val log: AppLog) {
    private val power = context.getSystemService(PowerManager::class.java)
    private val listener = PowerManager.OnThermalStatusChangedListener { s ->
        log.info("thermal status changed to ${statusName(s)}")
    }
    /** The first CPU of each cluster on the S22 (Snapdragon 8 Gen 1): little, big, prime. */
    private val clusters = listOf(0, 4, 7)
    private val cpuZones: List<File> = try {
        File("/sys/class/thermal").listFiles { f -> f.name.startsWith("thermal_zone") }.orEmpty()
            .filter { z -> runCatching { File(z, "type").readText().trim() }.getOrDefault("").startsWith("cpu-") }
            .map { File(it, "temp") }
    } catch (_: Exception) { emptyList() }

    fun start() = try { power.addThermalStatusListener(context.mainExecutor, listener) } catch (_: Exception) {}
    fun stop() = try { power.removeThermalStatusListener(listener) } catch (_: Exception) {}

    /** One line: thermal status and headroom, battery and hottest CPU temperature, each cluster's MHz now/max. */
    fun summary(): String {
        val status = runCatching { statusName(power.currentThermalStatus) }.getOrDefault("?")
        // 1.0 = the point where the system starts throttling; forecast 10 s ahead. NaN when unsupported.
        val headroom = runCatching { power.getThermalHeadroom(10) }.getOrDefault(Float.NaN)
            .let { if (it.isNaN()) "?" else "%.2f".format(it) }
        val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            ?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?.takeIf { it != Int.MIN_VALUE }?.let { "%.1f°C".format(it / 10.0) } ?: "?"
        val cpuTemp = cpuZones.mapNotNull { runCatching { it.readText().trim().toInt() }.getOrNull() }.maxOrNull()
            ?.let { "%.1f°C".format(it / 1000.0) } ?: "?"
        val mhz = clusters.joinToString(" ") { c ->
            val dir = "/sys/devices/system/cpu/cpu$c/cpufreq"
            "${khz("$dir/scaling_cur_freq")}/${khz("$dir/scaling_max_freq")}"
        }
        return "thermal $status, headroom $headroom, battery $battery, cpu $cpuTemp, MHz now/max $mhz"
    }

    /**
     * Whether the phone is holding the CPU back: a thermal status of light or worse, or the big or prime
     * cluster capped under 90% of its top speed. On 2026-12-25 the caps came down 10 minutes before the
     * status changed, and both came before the run's top-out.
     */
    fun throttled(): Boolean {
        val status = runCatching { power.currentThermalStatus }.getOrDefault(PowerManager.THERMAL_STATUS_NONE)
        if (status >= PowerManager.THERMAL_STATUS_LIGHT) return true
        return clusters.drop(1).any { c ->
            val dir = "/sys/devices/system/cpu/cpu$c/cpufreq"
            val cap = khz("$dir/scaling_max_freq")?.toLong()
            val top = khz("$dir/cpuinfo_max_freq")?.toLong()
            cap != null && top != null && cap < top * 0.9
        }
    }

    private fun khz(path: String) = runCatching { File(path).readText().trim().toLong() / 1000 }.getOrNull()?.toString() ?: "?"

    private fun statusName(s: Int) = when (s) {
        PowerManager.THERMAL_STATUS_NONE -> "none"
        PowerManager.THERMAL_STATUS_LIGHT -> "light"
        PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
        PowerManager.THERMAL_STATUS_SEVERE -> "severe"
        PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
        PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
        PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
        else -> "status $s"
    }
}
