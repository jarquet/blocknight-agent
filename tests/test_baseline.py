"""Baseline features and evaluation harness."""

from __future__ import annotations

import torch

from eval.harness import eval_seeds, linear_policy, play, summarize
from train.baseline_cem.features import NAMES, board_features


def _occ(rows: list[str]) -> torch.Tensor:
    """Rows top first; 'X' filled. Returns (1, 24, 10) bool."""
    occ = torch.zeros(1, 24, 10, dtype=torch.bool)
    for i, text in enumerate(reversed(rows)):
        for x, ch in enumerate(text):
            occ[0, i, x] = ch == "X"
    return occ


def _named(rows: list[str]) -> dict[str, float]:
    names = NAMES[2:11]
    return dict(zip(names, board_features(_occ(rows))[0].tolist()))


def test_empty_board():
    f = _named([])
    assert f["holes"] == 0 and f["aggregate_height"] == 0 and f["wells"] == 0
    assert f["row_transitions"] == 0
    assert f["col_transitions"] == 10  # the floor counts as filled: one floor-to-empty step per column


def test_holes_heights_and_transitions():
    f = _named(["X.........",
                "..........",  # cells under the X at column 0, rows 0-1, are holes
                ".XXXXXXXXX"])
    assert f["holes"] == 2
    assert f["hole_depth"] == 2  # one filled cell above each hole
    assert f["rows_with_holes"] == 2
    assert f["max_height"] == 3
    assert f["aggregate_height"] == 3 + 9
    assert f["bumpiness"] == 2
    # Column 0: floor -> empty, empty -> filled, filled -> empty above: 3.
    # Columns 1-9: floor -> filled (none), filled -> empty above: 1 each.
    assert f["col_transitions"] == 3 + 9


def test_wells():
    # A 3-deep well at column 9 between column 8 and the wall: 1 + 2 + 3 = 6.
    f = _named(["XXXXXXXXX.",
                "XXXXXXXXX.",
                "XXXXXXXXX."])
    assert f["wells"] == 6
    assert f["holes"] == 0


def test_harness_runs_and_dellacherie_survives():
    w = torch.tensor([-4.5, 3.42, -3.22, -9.35, -7.9, -3.39, 0, 0, 0, 0, 0, 0, -1e6])
    result = play(linear_policy(w), eval_seeds(4), cap=150)
    s = summarize(result, 150)
    assert s["games"] == 4 and s["capped"] == 4 and s["mean_lines"] > 50


def test_bad_weights_top_out():
    w = torch.zeros(len(NAMES))
    w[NAMES.index("aggregate_height")] = 1.0  # build as high as possible
    result = play(linear_policy(w), eval_seeds(4), cap=500)
    assert not any(result["capped"]) and max(result["pieces"]) < 200


def test_training_and_evaluation_seeds_are_disjoint():
    from train.baseline_cem.cem import training_seeds  # noqa: PLC0415

    evaluation = set(eval_seeds(1000))
    training = {s for seed in range(1, 4) for g in range(200) for s in training_seeds(seed, g, 64)}
    assert len(training) > 30_000
    assert not evaluation & training
