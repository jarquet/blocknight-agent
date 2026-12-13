"""Batched SplitMix64 7-bag on torch int64 tensors.

torch has no full uint64 support, so values are kept as int64 bit patterns: + and * wrap modulo
2^64 on CPU and CUDA, and logical right shifts are an arithmetic shift followed by a mask.
Checked against sim/reference/rng.py (and through it, Block Night) in tests/test_vectorized.py.
"""

from __future__ import annotations

import torch

from sim.reference.rng import GOLDEN_GAMMA, LONG_MAX, MIX_1, MIX_2, to_i64

_GAMMA = to_i64(GOLDEN_GAMMA)
_MIX1 = to_i64(MIX_1)
_MIX2 = to_i64(MIX_2)


def _ushr(z: torch.Tensor, k: int) -> torch.Tensor:
    return (z >> k) & ((1 << (64 - k)) - 1)


def _next(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    state = state + _GAMMA
    z = state
    z = (z ^ _ushr(z, 30)) * _MIX1
    z = (z ^ _ushr(z, 27)) * _MIX2
    return state, z ^ _ushr(z, 31)


def _next_bounded(state: torch.Tensor, bound: int) -> tuple[torch.Tensor, torch.Tensor]:
    limit = (LONG_MAX // bound) * bound
    state, z = _next(state)
    r = _ushr(z, 1)
    reject = r >= limit
    while bool(reject.any()):  # probability ~2^-60 per draw; kept for exactness
        new_state, z2 = _next(state)
        r = torch.where(reject, _ushr(z2, 1), r)
        state = torch.where(reject, new_state, state)
        reject = reject & (r >= limit)
    return state, r % bound


def bag_permutation(seed: torch.Tensor, bag: torch.Tensor) -> torch.Tensor:
    """(N,) seeds and bag indices -> (N, 7) piece codes (1..7).

    Fast path: draw without rejection, then check once (one host sync) whether any draw would have
    been rejected (probability ~2^-60 each); if so, redo exactly."""
    _, mixed = _next(seed + bag * _GAMMA)
    state = mixed
    pieces = torch.arange(1, 8, device=seed.device, dtype=torch.int64).expand(seed.shape[0], 7).clone()
    rows = torch.arange(seed.shape[0], device=seed.device)
    rejected = torch.zeros_like(seed, dtype=torch.bool)
    for i in range(6, 0, -1):
        bound = i + 1
        state, z = _next(state)
        r = _ushr(z, 1)
        rejected |= r >= (LONG_MAX // bound) * bound
        j = r % bound
        pi = pieces[:, i].clone()
        pieces[:, i] = pieces[rows, j]
        pieces[rows, j] = pi
    if bool(rejected.any()):
        return _bag_permutation_exact(seed, bag)
    return pieces


def _bag_permutation_exact(seed: torch.Tensor, bag: torch.Tensor) -> torch.Tensor:
    _, mixed = _next(seed + bag * _GAMMA)
    state = mixed
    pieces = torch.arange(1, 8, device=seed.device, dtype=torch.int64).expand(seed.shape[0], 7).clone()
    rows = torch.arange(seed.shape[0], device=seed.device)
    for i in range(6, 0, -1):
        state, j = _next_bounded(state, i + 1)
        pi = pieces[:, i].clone()
        pj = pieces[rows, j]
        pieces[:, i] = pj
        pieces[rows, j] = pi
    return pieces


def piece_at(seed: torch.Tensor, opening: torch.Tensor, opening_len: torch.Tensor,
             index: torch.Tensor) -> torch.Tensor:
    """Piece code at queue position `index`: the opening first, then the seeded 7-bag."""
    bag_index = (index - opening_len).clamp(min=0)
    from_bag = bag_permutation(seed, bag_index // 7).gather(1, (bag_index % 7).unsqueeze(1)).squeeze(1)
    in_opening = index < opening_len
    from_opening = opening.gather(1, index.clamp(max=opening.shape[1] - 1).unsqueeze(1)).squeeze(1)
    return torch.where(in_opening, from_opening, from_bag)
