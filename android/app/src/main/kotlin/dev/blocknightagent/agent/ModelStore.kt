package dev.blocknightagent.agent

import android.content.Context
import dev.blocknightagent.core.Marquee
import dev.blocknightagent.core.MarqueeBoard
import dev.blocknightagent.core.ModelSpec
import org.json.JSONObject
import java.io.File

/**
 * The trained models the agent can play, and which one it plays.
 *
 * - Bundled: every export/<name>.onnx (with its export/<name>.json) ships in the app as assets/models/.
 * - Installed: files/models/<name>.onnx (+ .json), copied in over adb without rebuilding the app
 *   (tools/phone_model.py install). An installed model replaces a bundled one of the same name.
 * - Active: the name in files/models/active.txt. The app's picker writes it, and so can adb
 *   (tools/phone_model.py use <name>). The running agent checks it every few seconds and switches between
 *   pieces.
 */
class ModelStore(private val context: Context) {
    data class Entry(val spec: ModelSpec, val bundled: Boolean)

    private val dir = File(context.filesDir, "models").apply { mkdirs() }
    val activeFile = File(dir, "active.txt")

    /** The models to choose from. The two of Player vs Adversary are not among them: a match always uses both. */
    fun list(): List<Entry> = all().filter { !it.spec.name.startsWith(MATCH_PREFIX) }

    /** A match model's bytes: "match_player" or "match_adversary". */
    fun loadMatch(name: String): ByteArray {
        val installed = File(dir, "$name.onnx")
        return if (installed.exists()) installed.readBytes() else context.assets.open("$ASSETS/$name.onnx").use { it.readBytes() }
    }

    fun matchChance(): ByteArray = context.assets.open("$ASSETS/match_chance.bin").use { it.readBytes() }

    private fun all(): List<Entry> {
        val out = LinkedHashMap<String, Entry>()
        for (f in context.assets.list(ASSETS).orEmpty().filter { it.endsWith(".onnx") }.sorted()) {
            val name = f.removeSuffix(".onnx")
            val json = runCatching { context.assets.open("$ASSETS/$name.json").bufferedReader().readText() }.getOrNull()
            out[name] = Entry(spec(name, json), bundled = true)
        }
        for (f in dir.listFiles { f -> f.name.endsWith(".onnx") }.orEmpty().sortedBy { it.name }) {
            val name = f.name.removeSuffix(".onnx")
            out[name] = Entry(spec(name, File(dir, "$name.json").takeIf { it.exists() }?.readText()), bundled = false)
        }
        return out.values.toList()
    }

    /** The chosen model's name, if it still exists; otherwise the default. */
    fun activeName(): String {
        val chosen = runCatching { activeFile.readText().trim() }.getOrNull()
        val names = list().map { it.spec.name }
        return chosen?.takeIf { it in names } ?: DEFAULT.takeIf { it in names } ?: names.first()
    }

    fun setActive(name: String) = activeFile.writeText(name + "\n")

    /** When the choice (or an installed model) last changed, to notice a switch made over adb. */
    fun stamp(): Long = maxOf(activeFile.lastModified(), dir.lastModified())

    fun load(name: String): Pair<ModelSpec, ByteArray> {
        val entry = list().first { it.spec.name == name }
        val installed = File(dir, "$name.onnx")
        val bytes = if (!entry.bundled && installed.exists()) installed.readBytes()
            else context.assets.open("$ASSETS/$name.onnx").use { it.readBytes() }
        return entry.spec to bytes
    }

    private fun spec(name: String, json: String?): ModelSpec {
        val j = json?.let { runCatching { JSONObject(it) }.getOrNull() } ?: return ModelSpec(name)
        val marquee = j.optJSONArray("tape_bottom_up")?.let { t ->
            val band = j.getJSONArray("band")
            Marquee.fromRows(List(t.length()) { t.getString(it) }, intArrayOf(band.getInt(0), band.getInt(1)),
                j.getDouble("margin").toFloat(), j.getDouble("gap").toFloat(), j.getDouble("missing").toFloat(),
                j.getDouble("cleared").toFloat())
        }
        val gamma = j.optDouble("gamma", 0.99).toFloat()
        val board = if (j.optString("mode") != "marquee_board") null else {
            val t = j.getJSONArray("tape_bottom_up")
            val band = j.getJSONArray("band")
            MarqueeBoard.Spec.fromRows(List(t.length()) { t.getString(it) }, intArrayOf(band.getInt(0), band.getInt(1)),
                j.getDouble("margin").toFloat(), j.getDouble("gap").toFloat(), j.getDouble("missing").toFloat(),
                j.getDouble("cleared").toFloat(), gamma)
        }
        return ModelSpec(name, context = j.optInt("context", 16), reward = j.optString("reward", "lines"),
            gamma = gamma, mode = j.optString("mode", "zen"),
            planes = j.optInt("planes", 1), marquee = if (board == null) marquee else null, marqueeBoard = board)
    }

    companion object {
        private const val MATCH_PREFIX = "match_"
        const val ASSETS = "models"
        const val DEFAULT = "value_v1"

        fun describe(s: ModelSpec) = "${s.name} (${s.reward}, ${s.mode})"
    }
}
