package dev.blocknightagent.core

/**
 * How long each move search took, by kind, for the periodic log: "ahead" (worked out while the last piece
 * was still falling), "quick ahead" (the same, with the quick search, while full searches are too slow),
 * "now" (the board did not match the plan, so the search ran with the piece in play) and "quick" (the same,
 * with the quick search, at high levels). Thread-safe; [summary]
 * reports and resets the window.
 */
class SearchTimes {
    private class Kind(var count: Int = 0, var total: Double = 0.0, var max: Double = 0.0,
                       var placements: Double = 0.0, var model: Double = 0.0, var over50: Int = 0)

    private val kinds = linkedMapOf<String, Kind>()

    @Synchronized
    fun record(kind: String, totalMs: Double, placementsMs: Double = 0.0, modelMs: Double = 0.0) {
        val k = kinds.getOrPut(kind) { Kind() }
        k.count++
        k.total += totalMs
        k.max = maxOf(k.max, totalMs)
        k.placements += placementsMs
        k.model += modelMs
        if (totalMs > 50) k.over50++
    }

    /** e.g. "ahead 190 avg 6.1 ms (placements 1.2, model 4.6) max 14, 0 over 50 ms; now 2 avg ..."; null if none. */
    @Synchronized
    fun summary(): String? {
        if (kinds.values.all { it.count == 0 }) return null
        val text = kinds.entries.filter { it.value.count > 0 }.joinToString("; ") { (name, k) ->
            "$name ${k.count} avg ${f(k.total / k.count)} ms (placements ${f(k.placements / k.count)}, " +
                "model ${f(k.model / k.count)}) max ${f(k.max)}, ${k.over50} over 50 ms"
        }
        kinds.clear()
        return text
    }

    private fun f(x: Double) = String.format(java.util.Locale.ROOT, "%.1f", x)
}
