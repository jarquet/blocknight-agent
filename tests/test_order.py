"""The stricter chance rule (sim/vectorized/order.py) against plain Python, and what it must guarantee."""

from __future__ import annotations

import math
import random
from collections import Counter

import pytest
import torch

from sim.vectorized import order as O

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def tables():
    return O.build(200_000, DEVICE, batch=5_000, every=5)


def plain(p: list[int]) -> list[int]:
    out = []
    for t in O.TESTS:
        w = p[-t[1]:] if len(t) > 1 else p
        c = [w.count(s) for s in range(7)]
        sq = sum(x * x for x in c)
        if t[0] == "spread": v = sq - len(w) ** 2 // 7
        elif t[0] == "even": v = len(w) ** 2 // 7 + 2000 - sq
        elif t[0] == "most": v = max(c)
        elif t[0] == "fewest": v = len(w) - min(c)
        elif t[0] == "sz": v = c[3] + c[4]
        elif t[0] == "same": v = sum(a == b for a, b in zip(w, w[t[2]:]))
        elif t[0] == "differ": v = sum(a != b for a, b in zip(w, w[t[2]:]))
        elif t[0] == "pairs": v = sum(x * x for x in Counter(zip(w, w[t[2]:])).values()) - (len(w) - t[2]) ** 2 // 49
        elif t[0] == "run": v = next((i for i, s in enumerate(reversed(p)) if s != p[-1]), len(p))
        else: v = max(p[::-1].index(s) if s in p else len(p) for s in range(7))
        out.append(min(max(v, 0), O.SIZE - 1))
    return out


@pytest.mark.parametrize("shapes", [7, 2])
def test_values_match_plain_python(shapes):
    rng = random.Random(shapes)
    picks = [[rng.randrange(7) for _ in range(O.LONG)] for _ in range(3)]
    h = O.History(torch.tensor(picks, device=DEVICE))
    for step in range(1100):
        if step % 97 == 0 or step > 1095:
            got = h.options().tolist()
            for g in range(3):
                for s in range(7):
                    assert got[g][s] == plain((picks[g] + [s])[-O.LONG:])
            assert h.picks().tolist() == [p[-O.LONG:] for p in picks]
        new = [rng.randrange(shapes) for _ in range(3)]
        for p, s in zip(picks, new):
            p.append(s)
        h = h.after(torch.tensor(new, device=DEVICE))


def test_a_random_dealer_is_under_p_about_p_of_the_time(tables):
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    r = O.OrderRules(4000, tables, 0.05, 3, DEVICE, seed=9)
    under, n = 0, 0
    for i in range(300):
        r.left.zero_()
        r.record(torch.randint(0, 7, (4000,), generator=gen, device=DEVICE))
        if i % 10 == 9:
            under, n = under + int((r.overall() <= math.log10(0.05)).sum()), n + 4000
    assert 0.035 < under / n < 0.065


@pytest.mark.parametrize("cycle", [[0, 2], [0, 2, 2, 0, 0, 2], [3, 4, 0], [0, 1, 2, 3, 4, 5, 6]])
def test_patterns_are_penalized(tables, cycle):
    r = O.OrderRules(8, tables, 0.005, 3, DEVICE)
    started = 0
    for i in range(280):
        started += int(r.record(torch.full((8,), cycle[i % len(cycle)], device=DEVICE)).sum())
    assert started >= 8 * 20


def test_there_is_always_a_free_pick_and_free_picks_lead_back(tables):
    r = O.OrderRules(256, tables, 0.005, 3, DEVICE)
    bad = torch.arange(256, device=DEVICE) % 2
    for _ in range(200):       # far past the limit: only two shapes, forced through
        r.left.zero_()
        r.record(torch.where(torch.rand(256, device=DEVICE) < 0.5, bad, bad + 2))
    assert (r.overall() < math.log10(0.005)).all()
    r.left.zero_()
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    for _ in range(1200):
        free = ~r.would_trigger()
        assert free.any(1).all()
        # a dealer that prefers the first shapes, among the free ones
        order = torch.rand(256, 7, generator=gen, device=DEVICE) - 0.1 * torch.arange(7, device=DEVICE)
        assert not r.record(order.masked_fill(~free, -9).argmax(1)).any()
    assert (r.overall() < math.log10(0.005)).float().mean() < 0.1


def test_take_join_and_inputs(tables):
    r = O.OrderRules(6, tables, 0.005, 3, DEVICE)
    for i in range(30):
        r.record(torch.randint(0, 7, (6,), device=DEVICE))
    idx = torch.tensor([4, 1], device=DEVICE)
    j = r.take(slice(0, 2)).join([r.take(slice(0, 2)), r.take(slice(2, 6))])
    assert torch.equal(j.extra(), r.extra()) and torch.equal(j.more(), r.more())
    assert torch.equal(r.take(idx).more(), r.more()[idx])
    assert r.extra().shape == (6, 28) and r.more().shape == (6, O.OrderRules.MORE)
    assert torch.equal(r.extra()[:, 7:14] > 0.5, r.would_trigger())
