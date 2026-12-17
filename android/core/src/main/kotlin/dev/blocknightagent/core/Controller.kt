package dev.blocknightagent.core

import kotlin.math.roundToInt

/** Buttons-mode pad keys (docs/rules-spec.md §12). */
enum class Key(val labels: List<String>) {
    // Content descriptions first (the whole key's bounds), then the visible glyph (as seen on the S22).
    LEFT(listOf("Move left", "←")), RIGHT(listOf("Move right", "→")), SOFT_DROP(listOf("Soft drop", "↓")),
    CCW(listOf("Rotate counter-clockwise", "⟲")), CW(listOf("Rotate clockwise", "⟳")),
    HOLD(listOf("Hold")), DROP(listOf("Hard drop", "⤓ Drop"));
}

/** A UI element seen through accessibility: its text (or content description) and bounds. */
data class Node(val text: String, val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val cx get() = (left + right) / 2
    val cy get() = (top + bottom) / 2
}

/** Where to tap for each key. */
data class Buttons(val centers: Map<Key, Pair<Int, Int>>) {
    operator fun get(k: Key) = centers.getValue(k)

    companion object {
        /** Measured on the S22 at 1080 x 2340 (rules-spec §13), scaled to the screen size. */
        fun defaults(width: Int, height: Int): Buttons {
            val sx = width / 1080.0
            val sy = height / 2340.0
            fun p(x: Int, y: Int) = (x * sx).roundToInt() to (y * sy).roundToInt()
            return Buttons(mapOf(
                Key.LEFT to p(116, 1938), Key.RIGHT to p(328, 1938), Key.SOFT_DROP to p(540, 1938),
                Key.CCW to p(752, 1938), Key.CW to p(964, 1938), Key.HOLD to p(223, 2100), Key.DROP to p(754, 2100),
            ))
        }

        /**
         * From the pad's accessibility nodes; any key not found keeps its default position. Only nodes in the
         * bottom quarter of the screen count: the hold box beside the well is also labelled "Hold".
         */
        fun fromNodes(nodes: List<Node>, width: Int, height: Int): Buttons {
            val d = defaults(width, height).centers.toMutableMap()
            val pad = nodes.filter { it.top > height * 0.75 }
            for (k in Key.entries) {
                k.labels.firstNotNullOfOrNull { label -> pad.firstOrNull { it.text.trim() == label } }
                    ?.let { d[k] = it.cx to it.cy }
            }
            return Buttons(d)
        }
    }
}

object GesturePlanner {
    /** Keys for a placement path ("H", "c"/"w" rotations, "L"/"R" shifts), ending with the hard drop. */
    fun keys(path: String): List<Key> = path.map {
        when (it) {
            'H' -> Key.HOLD
            'c' -> Key.CW
            'w' -> Key.CCW
            'L' -> Key.LEFT
            'R' -> Key.RIGHT
            else -> error("no key for path token $it")
        }
    } + Key.DROP
}

/** What kind of screen is showing, from accessibility text alone. */
enum class Screen { PLAYING, GAME_OVER, PAUSED, MENU, UNKNOWN }

object ScreenClassifier {
    fun classify(nodes: List<Node>): Screen {
        val texts = nodes.map { it.text.trim() }
        fun has(s: String) = texts.any { it.equals(s, ignoreCase = true) }
        fun contains(s: String) = texts.any { it.contains(s, ignoreCase = true) }
        return when {
            has("Run over") || has("Try again") -> Screen.GAME_OVER
            // The pause button itself is labelled "Paused" during play, so require the sheet's buttons.
            has("Resume") && (has("Restart") || has("Save and exit")) -> Screen.PAUSED
            Key.DROP.labels.any { has(it) } && has("Hold") -> Screen.PLAYING
            contains("Free play") || contains("Zen") || has("Play") -> Screen.MENU
            else -> Screen.UNKNOWN
        }
    }

    /** The button to press to get from a non-playing screen back into a Zen game, in order of preference. */
    fun exitTarget(screen: Screen, nodes: List<Node>): Node? {
        fun find(vararg options: String) = options.firstNotNullOfOrNull { o -> nodes.firstOrNull { it.text.trim().equals(o, true) } }
        return when (screen) {
            Screen.GAME_OVER -> find("Try again")
            Screen.PAUSED -> find("Resume")
            Screen.MENU -> nodes.firstOrNull { it.text.contains("Resume", true) && it.text.contains("Zen", true) }
                ?: find("Resume", "Free play", "Play")
            else -> null
        }
    }
}
