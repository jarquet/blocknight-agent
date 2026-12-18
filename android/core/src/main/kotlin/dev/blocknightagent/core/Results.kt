package dev.blocknightagent.core

/** One finished game, as the "Run over" sheet showed it. [level] is the Marathon level reached, if known. */
data class GameResult(
    val mode: String,
    val score: Long,
    val lines: Int,
    val pieces: Int,
    val level: Int?,
    val endedAtMs: Long,
)

/** What the free-play HUD line under the well says: the mode, and the level in Marathon. */
data class HudInfo(val mode: String, val level: Int?)

object FreePlayText {
    private val MARATHON = Regex("""^Lines\s+\d+\s*·\s*level\s+(\d+)$""", RegexOption.IGNORE_CASE)
    private val ZEN = Regex("""^Pieces\s+\d+$""", RegexOption.IGNORE_CASE)
    private val ULTRA = Regex("""^Score\s+[\d,]+\s*·\s*lines\s+\d+$""", RegexOption.IGNORE_CASE)
    private val SPRINT = Regex("""^\d+\s+lines?\s+to\s+go$""", RegexOption.IGNORE_CASE)

    /** The mode from the HUD line (Block Night's free_hud_* strings), or null if none is showing. */
    fun hud(nodes: List<Node>): HudInfo? {
        for (n in nodes) {
            val t = n.text.trim()
            MARATHON.find(t)?.let { return HudInfo("Marathon", it.groupValues[1].toInt()) }
            if (ZEN.matches(t)) return HudInfo("Zen", null)
            if (ULTRA.matches(t)) return HudInfo("Ultra", null)
            if (SPRINT.matches(t)) return HudInfo("Sprint", null)
        }
        return null
    }

    /**
     * "Score: 1234" and the like on the result sheet; null without a score. With [complete], also null until
     * the lines and pieces show too (the sheet slides in, and its lower rows can arrive a moment later).
     */
    fun result(nodes: List<Node>, hud: HudInfo?, now: Long, complete: Boolean = false): GameResult? {
        fun value(label: String): Long? = nodes.firstNotNullOfOrNull { n ->
            Regex("""^$label:\s*([\d,]+)$""", RegexOption.IGNORE_CASE).find(n.text.trim())
                ?.groupValues?.get(1)?.replace(",", "")?.toLongOrNull()
        }
        val score = value("Score") ?: return null
        if (complete && (value("Lines") == null || value("Pieces used") == null)) return null
        return GameResult(
            mode = hud?.mode ?: "Unknown",
            score = score,
            lines = (value("Lines") ?: 0).toInt(),
            pieces = (value("Pieces used") ?: 0).toInt(),
            level = hud?.level,
            endedAtMs = now,
        )
    }

    /** The rules the agent plans with: only Zen absorbs a top-out; every other mode ends on one. */
    fun rulesMode(hud: HudInfo?): Rules.Mode = if (hud == null || hud.mode == "Zen") Rules.Mode.ZEN else Rules.Mode.MARATHON
}

object HighScores {
    const val SIZE = 10

    /** True if [result] is a game already on the list: the same score card read again (the sheet stays up
     *  until a new game starts, so turning Run off and on in front of it shows it twice). */
    fun isRepeat(list: List<GameResult>, result: GameResult): Boolean =
        list.any { it.score == result.score && it.lines == result.lines && it.pieces == result.pieces }

    /** The best [SIZE] games by score (then lines; the earlier game first on a tie). A repeat is left out. */
    fun add(list: List<GameResult>, result: GameResult): List<GameResult> =
        if (isRepeat(list, result)) list else (list + result).sortedWith(
            compareByDescending<GameResult> { it.score }.thenByDescending { it.lines }.thenBy { it.endedAtMs }
        ).take(SIZE)
}
