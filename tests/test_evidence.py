"""The randomness measures of train/adversary/evidence.py."""

from __future__ import annotations

import math

import torch

from train.adversary import evidence as E
from train.adversary.dial import bits, odds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_random_matches_are_flagged_one_time_in_a_hundred_and_leaning_ones_nearly_always():
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    ref = E.Random(500, DEVICE)
    p = ref.overall(E.chi2(torch.randint(0, 7, (10_000, 500), generator=gen, device=DEVICE)))
    assert 0.006 < float((p <= 0.01).float().mean()) < 0.014
    w = torch.tensor([2.0, 1, 1, 1, 1, 1, 1], device=DEVICE).expand(1000, 7)
    p = ref.overall(E.chi2(torch.multinomial(w, 500, replacement=True, generator=gen)))
    assert float((p <= 0.01).float().mean()) > 0.9


def test_odds_and_their_distance_from_random():
    q = torch.tensor([[0.0, 1, 0, 0, 0, 0, 0]])
    mix, tilt = torch.tensor([0]), torch.tensor([1])
    at = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
    assert torch.allclose(odds(q, mix, at(0.0)), torch.full((1, 7), 1 / 7, dtype=torch.float64))
    assert abs(float(odds(q, mix, at(0.3))[0, 1]) - (0.3 + 0.7 / 7)) < 1e-9
    assert abs(float(odds(q, tilt, at(1.0))[0, 1]) - math.e / (math.e + 6)) < 1e-9
    assert abs(float(bits(odds(q, mix, at(1.0)))) - math.log2(7)) < 1e-9
