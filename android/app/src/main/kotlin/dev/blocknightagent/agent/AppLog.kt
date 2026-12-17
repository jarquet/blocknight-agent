package dev.blocknightagent.agent

import android.content.Context
import android.util.Log
import dev.blocknightagent.core.AgentLog
import dev.blocknightagent.core.Calibration
import dev.blocknightagent.core.Stats
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Local logging: rotating text logs (files/logs/agent.log, then .1 .. .4, 1 MB each) and a stats file
 * (files/stats.json). Read them with `adb shell run-as dev.blocknightagent.agent cat files/stats.json`.
 */
class AppLog(context: Context) : AgentLog {
    private val dir = File(context.filesDir, "logs").apply { mkdirs() }
    private val statsFile = File(context.filesDir, "stats.json")
    private val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)

    override fun info(msg: String) = write("I", msg)
    override fun warn(msg: String) = write("W", msg)

    @Synchronized
    private fun write(level: String, msg: String) {
        Log.println(if (level == "W") Log.WARN else Log.INFO, TAG, msg)
        val f = File(dir, "agent.log")
        if (f.length() > MAX_BYTES) rotate()
        f.appendText("${stamp.format(Date())} $level $msg\n")
    }

    private fun rotate() {
        for (i in KEEP - 1 downTo 1) {
            val src = File(dir, if (i == 1) "agent.log" else "agent.log.${i - 1}")
            if (src.exists()) src.renameTo(File(dir, "agent.log.$i"))
        }
    }

    @Synchronized
    fun saveStats(s: Stats, phase: String) {
        val json = JSONObject()
            .put("updated", stamp.format(Date())).put("phase", phase)
            .put("games", s.games).put("pieces", s.pieces).put("lines", s.lines).put("zen_clears", s.zenClears)
            .put("parse_failures", s.parseFailures).put("mismatched_pieces", s.mismatchedPieces)
            .put("recoveries", s.recoveries).put("unknown_screens", s.unknownScreens)
            .put("decision_ms_total", s.decisionMs)
            .put("best_lines_between_clears", s.bestLinesBetweenClears).put("lines_since_clear", s.linesSinceClear)
        val tmp = File(statsFile.path + ".tmp")
        tmp.writeText(json.toString(1))
        tmp.renameTo(statsFile)
    }

    fun loadStats(): Stats = try {
        val j = JSONObject(statsFile.readText())
        Stats(games = j.optInt("games"), pieces = j.optLong("pieces"), lines = j.optLong("lines"),
            zenClears = j.optLong("zen_clears"), parseFailures = j.optLong("parse_failures"),
            mismatchedPieces = j.optLong("mismatched_pieces"), recoveries = j.optLong("recoveries"),
            unknownScreens = j.optLong("unknown_screens"), decisionMs = j.optLong("decision_ms_total"),
            bestLinesBetweenClears = j.optLong("best_lines_between_clears"), linesSinceClear = j.optLong("lines_since_clear"))
    } catch (_: Exception) {
        Stats()
    }

    fun statsText(): String = try { statsFile.readText() } catch (_: Exception) { "no stats yet" }

    companion object {
        const val TAG = "BlockNightAgent"
        private const val MAX_BYTES = 1_000_000L
        private const val KEEP = 5
    }
}

/** Small persisted settings: the run switch and the calibration. */
object Prefs {
    private fun prefs(c: Context) = c.getSharedPreferences("agent", Context.MODE_PRIVATE)

    fun runEnabled(c: Context) = prefs(c).getBoolean("run", false)
    fun setRunEnabled(c: Context, on: Boolean) = prefs(c).edit().putBoolean("run", on).apply()

    fun calibration(c: Context): Calibration? {
        val p = prefs(c)
        if (!p.contains("cal_cell")) return null
        return Calibration(p.getFloat("cal_left", 0f).toDouble(), p.getFloat("cal_top", 0f).toDouble(),
            p.getFloat("cal_cell", 0f).toDouble(), p.getInt("cal_frame_left", 0), p.getInt("cal_frame_y", 0))
    }

    fun saveCalibration(c: Context, cal: Calibration) = prefs(c).edit()
        .putFloat("cal_left", cal.wellLeft.toFloat()).putFloat("cal_top", cal.wellTop.toFloat())
        .putFloat("cal_cell", cal.cell.toFloat()).putInt("cal_frame_left", cal.frameLeft)
        .putInt("cal_frame_y", cal.frameY).apply()

    fun clearCalibration(c: Context) = prefs(c).edit().remove("cal_cell").apply()
}
