"""Score definitions checked against direct loop implementations of the formulas."""

from __future__ import annotations

import numpy as np
import pytest

from conformal_triage.scores import (
    ScoreFunction,
    UnderTriageLoss,
    aps_scores,
    label_ranks,
    lac_scores,
    raps_scores,
    select_raps_hyperparameters,
    validate_simplex,
)


@pytest.fixture
def probs() -> np.ndarray:
    return np.random.default_rng(0).dirichlet(np.full(5, 0.6), size=300)


@pytest.mark.parametrize(
    "bad",
    [
        [[0.5, 0.6]],
        [[-0.1, 1.1]],
        [[np.nan, 1.0]],
        [0.5, 0.5],
        [[0.5, 0.5 + 2e-6]],
    ],
)
def test_simplex_validation_rejects(bad: list) -> None:
    with pytest.raises(ValueError):
        validate_simplex(bad)


def test_scores_match_definitions(probs: np.ndarray) -> None:
    rng = np.random.default_rng(1)
    u = rng.random(len(probs))
    lam, k_reg = 0.07, 2
    lac, det = lac_scores(probs), aps_scores(probs)
    rand, raps = aps_scores(probs, u), raps_scores(probs, lam, k_reg, u)
    for i, p in enumerate(probs):
        order = sorted(range(p.size), key=lambda c, p=p: -p[c])
        for y in range(p.size):
            r = order.index(y) + 1
            before = sum(p[c] for c in order[: r - 1])
            assert lac[i, y] == pytest.approx(1 - p[y])
            assert det[i, y] == pytest.approx(before + p[y])
            assert rand[i, y] == pytest.approx(before + u[i] * p[y])
            assert raps[i, y] == pytest.approx(
                before + u[i] * p[y] + lam * max(r - k_reg, 0)
            )


def test_score_bounds(probs: np.ndarray) -> None:
    u = np.random.default_rng(2).random(len(probs))
    for s in (lac_scores(probs), aps_scores(probs), aps_scores(probs, u)):
        assert s.min() >= 0 and s.max() <= 1 + 1e-12
    assert (aps_scores(probs, u) <= aps_scores(probs) + 1e-12).all()
    assert raps_scores(probs, 0.5, 1).max() <= 1 + 0.5 * 4 + 1e-12


def test_raps_monotone_in_lambda_and_k_reg(probs: np.ndarray) -> None:
    u = np.random.default_rng(3).random(len(probs))
    grid = [raps_scores(probs, lam, 2, u) for lam in (0.0, 0.01, 0.1, 1.0)]
    for lo, hi in zip(grid, grid[1:], strict=False):
        assert (hi >= lo).all()
    ranks = label_ranks(probs)
    assert np.array_equal(grid[0][ranks <= 2], grid[-1][ranks <= 2])
    by_k = [raps_scores(probs, 0.1, k, u) for k in (1, 2, 3, 4, 5)]
    for lo, hi in zip(by_k[1:], by_k, strict=False):
        assert (hi >= lo).all()
    assert np.array_equal(by_k[-1], aps_scores(probs, u))


def test_tie_breaking_is_deterministic() -> None:
    p = np.full((4000, 4), 0.25)
    assert np.array_equal(label_ranks(p)[0], [1, 2, 3, 4])
    a = label_ranks(p, np.random.default_rng(5))
    assert np.array_equal(a, label_ranks(p, np.random.default_rng(5)))
    # Random tie-breaking is unbiased: each class has mean rank 2.5 (s.e. 0.018).
    assert np.abs(a.mean(axis=0) - 2.5).max() < 0.08


def test_randomized_score_needs_generator(probs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        ScoreFunction("aps", randomized=True)(probs)


def test_raps_selector_reproducible_and_feasible() -> None:
    rng = np.random.default_rng(6)
    p = rng.dirichlet(np.full(5, 0.4), size=600)
    y = np.array([rng.choice(5, p=row) for row in p])
    first = select_raps_hyperparameters(p, y, 0.1, np.random.default_rng(7))
    assert first == select_raps_hyperparameters(p, y, 0.1, np.random.default_rng(7))
    assert first.feasible and first.coverage >= 0.9


def test_loss_values() -> None:
    loss = UnderTriageLoss(np.array([1.0, 0.6, 0.3]), eta=0.1)
    sets = np.array(
        [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1]], dtype=bool
    )
    expected = {
        0: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        1: [0.6, 0.6, 0.0, 0.1, 0.1, 0.0],
        2: [0.3, 0.0, 0.1, 0.1, 0.0, 0.0],
    }
    for y, values in expected.items():
        assert loss(sets, np.full(6, y)) == pytest.approx(values)


def test_loss_rejects_invalid_parameters() -> None:
    for w, eta in (
        ([1.0, 1.0, 0.5], 0.1),  # not strictly decreasing
        ([1.0, 0.5, 0.0], 0.0),  # not positive
        ([1.0, 0.5, 0.3], 0.3),  # eta outside [0, 0.25]
        ([1.0, 0.5, 0.1], 0.2),  # eta above the smallest weight: not monotone
    ):
        with pytest.raises(ValueError):
            UnderTriageLoss(np.array(w), eta)
