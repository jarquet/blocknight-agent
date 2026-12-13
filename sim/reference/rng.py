"""SplitMix64 and the seeded 7-bag (rules spec §4).

Mirrors `core/random/SplitMix64.kt` and `core/random/BagRandomizer.kt` bit for bit. Kotlin's
signed 64-bit arithmetic is modelled with unsigned values masked to 64 bits.
"""

from __future__ import annotations

from .pieces import PIECE_ORDER, PieceType

MASK64 = (1 << 64) - 1
GOLDEN_GAMMA = 0x9E3779B97F4A7C15
MIX_1 = 0xBF58476D1CE4E5B9
MIX_2 = 0x94D049BB133111EB
LONG_MAX = (1 << 63) - 1


def to_u64(value: int) -> int:
    """Interpret a (possibly negative) Kotlin Long as an unsigned 64-bit value."""
    return value & MASK64


def to_i64(value: int) -> int:
    """Interpret an unsigned 64-bit value as a signed Kotlin Long."""
    value &= MASK64
    return value - (1 << 64) if value >> 63 else value


class SplitMix64:
    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = to_u64(seed)

    def next_long(self) -> int:
        """Next output as an unsigned 64-bit integer."""
        self.state = (self.state + GOLDEN_GAMMA) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * MIX_1) & MASK64
        z = ((z ^ (z >> 27)) * MIX_2) & MASK64
        return z ^ (z >> 31)

    def next_bounded(self, bound: int) -> int:
        """Uniform integer in [0, bound), rejection-sampled like the Kotlin version."""
        if bound <= 0:
            raise ValueError("bound must be positive")
        limit = (LONG_MAX // bound) * bound
        while True:
            r = self.next_long() >> 1
            if r < limit:
                return r % bound

    @staticmethod
    def mix(value: int) -> int:
        return SplitMix64(value).next_long()


def bag_permutation(seed: int, bag: int) -> list[PieceType]:
    rng = SplitMix64(SplitMix64.mix(to_u64(seed) + bag * GOLDEN_GAMMA))
    pieces = list(PIECE_ORDER)
    for i in range(len(pieces) - 1, 0, -1):
        j = rng.next_bounded(i + 1)
        pieces[i], pieces[j] = pieces[j], pieces[i]
    return pieces


def piece_at(seed: int, opening: tuple[PieceType, ...], index: int) -> PieceType:
    if index < len(opening):
        return opening[index]
    bag_index = index - len(opening)
    return bag_permutation(seed, bag_index // 7)[bag_index % 7]
