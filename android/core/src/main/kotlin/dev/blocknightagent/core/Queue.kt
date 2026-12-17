package dev.blocknightagent.core

/** Where pieces come from: index 0 is the first piece of the game (or of the observed window). */
fun interface PieceQueue {
    /** The piece at [index], or null if it is not known (beyond what the phone shows). */
    fun at(index: Int): PieceType?
}

/** The pieces the phone shows: the active piece, then the 3 previews. */
class ObservedQueue(private val pieces: List<PieceType>) : PieceQueue {
    override fun at(index: Int): PieceType? = pieces.getOrNull(index)
}

/** Block Night's seeded 7-bag with an optional fixed opening (spec §4); a port of `sim/reference/rng.py`. */
class BagQueue(private val seed: Long, private val opening: List<PieceType> = emptyList()) : PieceQueue {
    private val bags = HashMap<Long, List<PieceType>>()

    override fun at(index: Int): PieceType {
        if (index < opening.size) return opening[index]
        val i = (index - opening.size).toLong()
        return bags.getOrPut(i / 7) { bagPermutation(seed, i / 7) }[(i % 7).toInt()]
    }

    companion object {
        private const val GOLDEN_GAMMA = -0x61c8864680b583ebL // 0x9E3779B97F4A7C15

        class SplitMix64(var state: Long) {
            fun nextLong(): Long {
                state += GOLDEN_GAMMA
                var z = state
                z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L // 0xBF58476D1CE4E5B9
                z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L // 0x94D049BB133111EB
                return z xor (z ushr 31)
            }

            fun nextBounded(bound: Int): Int {
                val limit = (Long.MAX_VALUE / bound) * bound
                while (true) {
                    val r = nextLong() ushr 1
                    if (r < limit) return (r % bound).toInt()
                }
            }
        }

        fun mix(value: Long): Long = SplitMix64(value).nextLong()

        fun bagPermutation(seed: Long, bag: Long): List<PieceType> {
            val rng = SplitMix64(mix(seed + bag * GOLDEN_GAMMA))
            val pieces = PieceType.entries.toMutableList()
            for (i in pieces.size - 1 downTo 1) {
                val j = rng.nextBounded(i + 1)
                val tmp = pieces[i]; pieces[i] = pieces[j]; pieces[j] = tmp
            }
            return pieces
        }
    }
}
