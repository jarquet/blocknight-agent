package pt.tiago.blocknight.core.oracle

import pt.tiago.blocknight.core.model.ActivePiece
import pt.tiago.blocknight.core.model.Board
import pt.tiago.blocknight.core.model.Command
import pt.tiago.blocknight.core.model.GameState
import pt.tiago.blocknight.core.model.Mode
import pt.tiago.blocknight.core.model.Objective
import pt.tiago.blocknight.core.model.Outcome
import pt.tiago.blocknight.core.model.PieceType
import pt.tiago.blocknight.core.model.Rules
import pt.tiago.blocknight.core.random.BagRandomizer
import pt.tiago.blocknight.core.rules.Engine
import pt.tiago.blocknight.core.search.Placement
import pt.tiago.blocknight.core.search.PlacementFinder
import pt.tiago.blocknight.core.search.PlacementReplay
import java.io.File
import java.util.SplittableRandom
import java.util.zip.GZIPOutputStream

/**
 * Writes three JSON-lines logs from Block Night's real engine:
 *
 *  - bags.jsonl.gz: the first bags of the 7-bag randomizer for random seeds.
 *  - tick_games.jsonl.gz: random rules + random per-tick commands, and the full-state hash after every tick.
 *  - placement_games.jsonl.gz: step-mode games; for every piece, the PlacementFinder result (count + digest),
 *    the chosen index, and the full-state hash after lockAndSpawn.
 *
 * The full-state hash covers every field the Python port keeps (sim/reference/engine.full_state_values);
 * the field order here must match that function.
 */
fun main(args: Array<String>) {
    val opts = args.toList().chunked(2).associate { it[0].removePrefix("--") to it.getOrElse(1) { "" } }
    val out = File(opts["out"] ?: "out").apply { mkdirs() }
    val seed = opts["seed"]?.toLong() ?: 20261212L
    val tickGames = opts["tick-games"]?.toInt() ?: 200
    val tickLimit = opts["tick-limit"]?.toInt() ?: 2000
    val placementGames = opts["placement-games"]?.toInt() ?: 200
    val pieceLimit = opts["piece-limit"]?.toInt() ?: 150
    val rng = SplittableRandom(seed)

    gz(File(out, "bags.jsonl.gz")).use { w ->
        repeat(50) {
            val s = if (it < 5) listOf(0L, 1L, -1L, Long.MAX_VALUE, Long.MIN_VALUE)[it] else rng.nextLong()
            val bags = (0 until 20).joinToString(",") { b -> "\"" + BagRandomizer.bagPermutation(s, b).joinToString("") { p -> p.name } + "\"" }
            w.write("{\"seed\":$s,\"bags\":[$bags]}\n")
        }
    }

    gz(File(out, "tick_games.jsonl.gz")).use { w ->
        repeat(tickGames) {
            val rules = randomRules(rng)
            var state = Engine.newGame(rules)
            val cmds = ArrayList<String>()
            val hashes = arrayListOf(fullHash(state))
            val profile = rng.nextInt(3) // 0 = calm, 1 = busy, 2 = frantic
            while (cmds.size < tickLimit && state.outcome == null) {
                val c = randomCommands(rng, profile)
                state = Engine.step(state, c).state
                cmds += c.joinToString("") { cmd -> cmd.ordinal.toString() }
                hashes += fullHash(state)
            }
            w.write("{\"rules\":${rulesJson(rules)},\"commands\":${strList(cmds)},\"hashes\":${strList(hashes)}}\n")
        }
    }

    gz(File(out, "placement_games.jsonl.gz")).use { w ->
        repeat(placementGames) {
            val rules = randomRules(rng)
            var state = Engine.newGame(rules)
            val steps = ArrayList<String>()
            val initial = fullHash(state)
            // 0 = uniform random; 1 = greedy (exercises quads, T-spins, combos, B2B, perfect clears); 2 = greedy with 10% random.
            val policy = rng.nextInt(3)
            while (steps.size < pieceLimit && state.outcome == null && state.active != null) {
                val placements = PlacementFinder.find(state)
                if (placements.isEmpty()) break
                val choice = if (policy == 0 || (policy == 2 && rng.nextInt(10) == 0)) {
                    rng.nextInt(placements.size)
                } else {
                    greedy(state, placements, rng)
                }
                state = PlacementReplay.apply(state, placements[choice])
                steps += "{\"n\":${placements.size},\"digest\":\"${placementDigest(placements)}\",\"choice\":$choice," +
                    "\"path\":\"${pathOf(placements[choice])}\",\"hash\":\"${fullHash(state)}\"}"
            }
            w.write("{\"rules\":${rulesJson(rules)},\"initial\":\"$initial\",\"steps\":[${steps.joinToString(",")}]}\n")
        }
    }
    println("wrote ${out.absolutePath}")
}

/** Index of the best placement by a simple hand-tuned evaluation, ties broken at random. */
private fun greedy(state: GameState, placements: List<Placement>, rng: SplittableRandom): Int {
    var best = Double.NEGATIVE_INFINITY
    var bestIndex = 0
    var ties = 0
    for ((i, p) in placements.withIndex()) {
        val after = PlacementReplay.apply(state, p)
        val v = evaluate(state, after)
        if (v > best) { best = v; bestIndex = i; ties = 1 }
        else if (v == best && rng.nextInt(++ties) == 0) bestIndex = i
    }
    return bestIndex
}

private fun evaluate(before: GameState, after: GameState): Double {
    val board = after.board.toIntArray()
    var aggregate = 0
    var holes = 0
    var bumpiness = 0
    var previous = -1
    for (x in 0 until Board.WIDTH) {
        var height = 0
        for (y in Board.HEIGHT - 1 downTo 0) if (board[y * Board.WIDTH + x] != 0) { height = y + 1; break }
        for (y in 0 until height) if (board[y * Board.WIDTH + x] == 0) holes++
        aggregate += height
        if (previous >= 0) bumpiness += kotlin.math.abs(height - previous)
        previous = height
    }
    val lost = after.outcome is Outcome.Lost
    val zen = after.zenClears > before.zenClears
    return (after.score - before.score) * 0.05 - aggregate * 0.5 - holes * 3.0 - bumpiness * 0.3 -
        (if (lost || zen) 1000.0 else 0.0)
}

private fun gz(f: File) = GZIPOutputStream(f.outputStream()).bufferedWriter()

private val MODES = listOf(Mode.ZEN, Mode.ZEN, Mode.MARATHON, Mode.SPRINT, Mode.ULTRA)

private fun randomRules(rng: SplittableRandom): Rules {
    val mode = MODES[rng.nextInt(MODES.size)]
    val opening = if (rng.nextInt(5) == 0) List(1 + rng.nextInt(14)) { PieceType.entries[rng.nextInt(7)] } else emptyList()
    val board = IntArray(Board.WIDTH * Board.HEIGHT)
    val choice = rng.nextInt(10)
    if (choice < 3) {
        // Garbage-like rows of mino colors, one or two holes each.
        val rows = 1 + rng.nextInt(if (choice == 0) 18 else 8)
        for (y in 0 until rows) {
            for (x in 0 until Board.WIDTH) board[y * Board.WIDTH + x] = 1 + rng.nextInt(7)
            repeat(1 + rng.nextInt(2)) { board[y * Board.WIDTH + rng.nextInt(Board.WIDTH)] = 0 }
        }
    } else if (choice == 3) {
        // Sparse random cells, including overhangs (spin setups).
        repeat(rng.nextInt(60)) { board[rng.nextInt(Board.WIDTH * 14)] = 1 + rng.nextInt(7) }
    }
    return Rules(
        mode = mode,
        speedLevel = 1 + rng.nextInt(15),
        previewCount = 3,
        allowHold = rng.nextInt(4) != 0,
        seed = rng.nextLong(),
        garbageSeed = 0,
        opening = opening,
        initialBoard = Board.of(board),
        objective = if (mode == Mode.SPRINT) Objective.Lines(40) else null,
        maxPieces = null,
        risingGarbage = null,
    )
}

private fun randomCommands(rng: SplittableRandom, profile: Int): List<Command> {
    val pNone = intArrayOf(85, 55, 20)[profile]
    if (rng.nextInt(100) < pNone) return emptyList()
    val n = 1 + rng.nextInt(if (profile == 2) 3 else 2)
    return List(n) {
        // Hard drop is rarer so pieces also lock through gravity and lock delay.
        val r = rng.nextInt(100)
        when {
            r < 20 -> Command.SHIFT_LEFT
            r < 40 -> Command.SHIFT_RIGHT
            r < 55 -> Command.ROTATE_CW
            r < 68 -> Command.ROTATE_CCW
            r < 76 -> Command.SOFT_DROP_START
            r < 84 -> Command.SOFT_DROP_STOP
            r < 89 -> Command.HARD_DROP
            r < 95 -> Command.HOLD
            else -> Command.SONIC_DROP
        }
    }
}

private fun rulesJson(r: Rules): String {
    val board = r.initialBoard.toIntArray()
    val cells = board.indices.filter { board[it] != 0 }.joinToString(",") { "[$it,${board[it]}]" }
    return "{\"mode\":\"${r.mode.name}\",\"speed\":${r.speedLevel},\"hold\":${r.allowHold},\"seed\":${r.seed}," +
        "\"opening\":\"${r.opening.joinToString("") { it.name }}\",\"cells\":[$cells]," +
        "\"objective_lines\":${(r.objective as? Objective.Lines)?.n ?: "null"}}"
}

private fun strList(xs: List<String>): String = xs.joinToString(",", "[", "]") { "\"$it\"" }

private fun pathOf(p: Placement): String = (if (p.hold) "H" else "") + p.path

private const val FNV_OFFSET = -3750763034362895579L
private const val FNV_PRIME = 1099511628211L

private class Fnv {
    var h = FNV_OFFSET
    fun mix(v: Long) { h = (h xor v) * FNV_PRIME }
    fun mix(v: Int) = mix(v.toLong())
    fun mix(v: Boolean) = mix(if (v) 1L else 0L)
    fun hex(): String = java.lang.Long.toHexString(h).padStart(16, '0')
}

/** Same order as sim/reference/engine.full_state_values. */
fun fullHash(s: GameState): String {
    val f = Fnv()
    for (cell in s.board.toIntArray()) f.mix(cell)
    val a: ActivePiece? = s.active
    if (a != null) { f.mix(a.type.code); f.mix(a.rot); f.mix(a.x); f.mix(a.y) } else repeat(4) { f.mix(0) }
    f.mix(s.are); f.mix(s.nextIndex); f.mix(s.hold?.code ?: 0); f.mix(s.holdUsed)
    f.mix(s.lockTimer); f.mix(s.resets); f.mix(s.lowestY); f.mix(s.gravityAcc); f.mix(s.softDrop)
    f.mix(s.lastWasRotation); f.mix(s.lastKick); f.mix(s.bufferedRotation); f.mix(s.bufferedHold)
    f.mix(s.combo); f.mix(s.streak); f.mix(s.backToBack); f.mix(s.score); f.mix(s.lines); f.mix(s.pieces)
    f.mix(s.quads); f.mix(s.tspins); f.mix(s.perfectClears); f.mix(s.maxStreak); f.mix(s.zenClears)
    f.mix(s.ticks); f.mix(outcomeCode(s.outcome))
    return f.hex()
}

private fun outcomeCode(o: Outcome?): Long = when (o) {
    null -> 0L
    Outcome.Won -> 1L
    Outcome.TimeUp -> 2L
    is Outcome.Lost -> 10L + o.reason.ordinal
}

/** FNV over every placement in order: hold, final piece, lastWasRotation, lastKick, then the path tokens. */
fun placementDigest(ps: List<Placement>): String {
    val f = Fnv()
    for (p in ps) {
        f.mix(p.hold); f.mix(p.piece.type.code); f.mix(p.piece.rot); f.mix(p.piece.x); f.mix(p.piece.y)
        f.mix(p.lastWasRotation); f.mix(p.lastKick)
        for (c in p.path) f.mix(c.code)
        f.mix(-1)
    }
    return f.hex()
}
