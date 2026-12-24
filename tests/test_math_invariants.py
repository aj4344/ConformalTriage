"""Monte Carlo and exhaustive checks of the theorems the package relies on.

Seeds are fixed. Where a guarantee is an inequality on an expectation, the design is chosen
so that the theoretical slack is several standard errors wide, and the comparison is made
without a tolerance unless the docstring says otherwise.
"""

from __future__ import annotations

import logging
from itertools import product

import numpy as np
import pytest
from scipy import stats

from conformal_triage.bounds import (
    clopper_pearson_upper,
    hoeffding_upper,
    kish_effective_sample_size,
)
from conformal_triage.data import ClinicalShiftDGP, child_rng
from conformal_triage.escalation import (
    Route,
    evaluate_routing,
    route_sets,
    route_softmax,
    tune_softmax_threshold,
)
from conformal_triage.predictors import (
    ConformalRiskController,
    DomainClassifierRatio,
    MondrianConformalPredictor,
    SplitConformalPredictor,
    WeightedShiftConformalPredictor,
    crc_threshold,
)
from conformal_triage.quantiles import beta_coverage_params, conformal_quantile
from conformal_triage.scores import ScoreFunction, UnderTriageLoss

DGP = ClinicalShiftDGP()
BETA_DIRECTION = np.array([1.0, 0.3, 0.3, 0.0, 0.3, 0.0])
BETA_DIRECTION /= np.linalg.norm(BETA_DIRECTION)


def misspecified_probs(x: np.ndarray) -> np.ndarray:
    """A fixed imperfect model: the true posterior computed without age or subgroup effects.

    Validity must hold for any fixed model, and a wrong one keeps the tests from depending
    on well-calibrated probabilities.
    """
    blind = x.copy()
    blind[:, 0] = 0.0
    blind[:, -1] = 0.0
    return DGP.posterior(blind)


def coverage(sets: np.ndarray, y: np.ndarray) -> float:
    return float(sets[np.arange(y.size), y].mean())


def test_beta_distribution_ks_goodness_of_fit() -> None:
    """Realized coverage follows Beta(k, n+1-k).

    Scores are Exp(1), so coverage given the calibration set is F(q) in closed form and no
    finite test sample blurs the law. n = 104 puts the theoretical mean 95/105 near the
    middle of [1 - alpha, 1 - alpha + 1/(n+1)], about five standard errors from both ends.
    """
    n, alpha, trials = 104, 0.1, 1000
    rng = child_rng(900)
    q = np.array([conformal_quantile(rng.exponential(size=n), alpha) for _ in range(trials)])
    realized = 1 - np.exp(-q)
    law = beta_coverage_params(n, alpha)
    assert (law.a, law.b) == (95, 10)
    assert stats.kstest(realized, stats.beta(law.a, law.b).cdf).pvalue > 0.01
    assert 1 - alpha <= realized.mean() <= 1 - alpha + 1 / (n + 1)
    # The test has power: a rank wrong by one is rejected.
    assert stats.kstest(realized, stats.beta(law.a - 1, law.b + 1).cdf).pvalue < 1e-6


def test_mondrian_class_coverage_guarantee() -> None:
    """Mondrian CP covers every class; marginal CP under-covers the 3% class by over 0.03.

    Mondrian validity is conditional on the class counts, so they are fixed at the DGP
    prevalences for n = 500 (minority class: 15 points).
    """
    alphas = {0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1}
    counts = np.array([15, 34, 124, 204, 123])
    pool_x, pool_y = DGP.sample(400_000, child_rng(901, 0))
    pool_p = misspecified_probs(pool_x)
    by_class = [np.flatnonzero(pool_y == c) for c in range(5)]
    tx, ty = DGP.sample(100_000, child_rng(901, 1))
    tp = misspecified_probs(tx)
    mondrian, marginal = np.zeros((300, 5)), np.zeros((300, 5))
    for t in range(300):
        rng = child_rng(901, 2, t)
        idx = np.concatenate(
            [rng.choice(m, c, replace=False) for m, c in zip(by_class, counts, strict=True)]
        )
        p, y = pool_p[idx], pool_y[idx]
        mo = MondrianConformalPredictor(alphas).calibrate(p, y).predict(tp)
        ma = SplitConformalPredictor(0.1).calibrate(p, y).predict(tp)
        for c in range(5):
            mondrian[t, c] = mo[ty == c, c].mean()
            marginal[t, c] = ma[ty == c, c].mean()
    assert (mondrian.mean(axis=0) >= 0.9).all()
    assert marginal.mean(axis=0)[0] < 0.9 - 0.03


def test_mondrian_saturation_warning(caplog: pytest.LogCaptureFixture) -> None:
    """A stratum below ceil(1/alpha) - 1 warns and enters every set."""
    x, y = DGP.sample(400, child_rng(902))
    keep = np.concatenate([np.flatnonzero(y == 0)[:8], np.flatnonzero(y != 0)])
    p = misspecified_probs(x)
    with caplog.at_level(logging.WARNING):
        model = MondrianConformalPredictor(0.1).calibrate(p[keep], y[keep])
    assert model.saturated_.tolist() == [True, False, False, False, False]
    assert "stratum 0 is saturated" in caplog.text
    assert model.predict(p)[:, 0].all()


def test_crc_loss_monotonicity_and_risk_bound() -> None:
    """The loss is monotone over all nested set pairs, and CRC controls its expectation."""
    k = 5
    loss = UnderTriageLoss.default(k)
    subsets = np.array(list(product([False, True], repeat=k)))
    values = np.stack([loss(subsets, np.full(len(subsets), y)) for y in range(k)])
    nested = (subsets[:, None, :] <= subsets[None, :, :]).all(axis=2)
    small, large = np.nonzero(nested)
    assert (values[:, large] <= values[:, small] + 1e-15).all()

    # Along the threshold path of an actual score.
    x, y = DGP.sample(2000, child_rng(903, 0))
    s = ScoreFunction("aps", randomized=True)(misspecified_probs(x), child_rng(903, 1))
    path = np.stack([loss(s <= tau, y) for tau in np.linspace(-0.01, 1.01, 60)])
    assert (np.diff(path, axis=0) <= 1e-15).all()

    alpha_risk, risks = 0.05, []
    tx, ty = DGP.sample(100_000, child_rng(903, 2))
    tp = misspecified_probs(tx)
    for t in range(200):
        rng = child_rng(903, 3, t)
        cx, cy = DGP.sample(200, rng)
        crc = ConformalRiskController(alpha_risk, loss).calibrate(misspecified_probs(cx), cy)
        risks.append(loss(crc.predict(tp), ty).mean())
    assert np.mean(risks) <= alpha_risk
    # Not vacuous: within the 2B/(n+1) tightness margin of Angelopoulos et al. (2024), Thm 2,
    # up to Monte Carlo error.
    se = np.std(risks, ddof=1) / np.sqrt(len(risks))
    assert np.mean(risks) >= alpha_risk - 2 * loss.bound / 201 - 3 * se


def test_loss_monotonicity_fails_when_eta_exceeds_smallest_weight() -> None:
    """Counterexample motivating the constructor check: y = 2, sets {} and {0}."""
    w, eta = np.array([1.0, 0.5, 0.1]), 0.2
    empty_set_loss, overtriage_loss = w[2], eta
    assert overtriage_loss > empty_set_loss
    with pytest.raises(ValueError, match="not be monotone"):
        UnderTriageLoss(w, eta)


def test_crc_threshold_matches_brute_force() -> None:
    """The cumulative-sum solver agrees with direct evaluation at every breakpoint."""
    loss = UnderTriageLoss.default(4)
    rng = np.random.default_rng(4)
    for _ in range(150):
        n = int(rng.integers(1, 40))
        s = rng.integers(0, 12, (n, 4)) / 12.0  # coarse values force ties
        y = rng.integers(0, 4, n)
        alpha = float(rng.uniform(0.02, 0.9))
        feasible = [
            tau
            for tau in (-np.inf, *np.unique(s))
            if loss(s <= tau, y).sum() + loss.bound <= alpha * (n + 1) + 1e-9
        ]
        assert crc_threshold(s, y, loss, alpha) == (min(feasible) if feasible else np.inf)


def test_crc_needs_breakpoints_of_all_labels() -> None:
    """Restricting candidates to true-label scores can overshoot the infimum.

    All 50 points have y = 1 and scores (0.4, 0.9, 0.95). At tau = 0.4 the emergency label
    enters and the loss falls from w(1) to eta, which already meets the target; the smallest
    true-label score is 0.9.
    """
    loss = UnderTriageLoss.default(3, eta=0.1)
    s, y = np.tile([0.4, 0.9, 0.95], (50, 1)), np.ones(50, dtype=int)
    assert crc_threshold(s, y, loss, 0.2) == 0.4
    assert conformal_quantile(s[:, 1], 0.2) == 0.9


def test_weighted_cp_shift_invariance() -> None:
    """Oracle weighting restores coverage under exponential tilting; no weighting loses it."""
    beta = 0.9 * BETA_DIRECTION
    alpha, n = 0.1, 500
    weighted, unweighted = [], []
    for t in range(300):
        rng = child_rng(905, t)
        cx, cy = DGP.sample(n, rng)
        tx, ty = DGP.sample(2000, rng, beta)
        cp, tp = misspecified_probs(cx), misspecified_probs(tx)
        oracle = WeightedShiftConformalPredictor(alpha, lambda x: DGP.density_ratio(x, beta))
        weighted.append(coverage(oracle.calibrate(cp, cy, cx).predict(tp, tx), ty))
        plain = SplitConformalPredictor(alpha).calibrate(cp, cy)
        unweighted.append(coverage(plain.predict(tp), ty))
    assert np.mean(weighted) >= 1 - alpha - 0.005
    assert np.mean(unweighted) < 1 - alpha - 0.04


def test_exponential_tilt_is_exact() -> None:
    """Self-normalized importance weighting of source draws matches direct shifted draws."""
    beta = np.array([0.4, -0.2, 0.1, 0.0, 0.3, 0.7])
    rng = child_rng(906)
    xs, xt = DGP.sample_x(400_000, rng), DGP.sample_x(400_000, rng, beta)
    w = DGP.density_ratio(xs, beta)
    assert np.allclose((w[:, None] * xs).sum(0) / w.sum(), xt.mean(0), atol=0.012)
    ess = kish_effective_sample_size(w) / w.size
    assert ess == pytest.approx(DGP.asymptotic_ess_fraction(beta), rel=0.03)


def test_dgp_prevalence_is_exact() -> None:
    _, y = DGP.sample(400_000, child_rng(907))
    assert np.allclose(np.bincount(y) / y.size, DGP.prevalence, atol=0.003)


def test_domain_classifier_recovers_tilt() -> None:
    """For exponential tilting the log ratio is linear, so its slope estimates beta."""
    beta = 0.6 * BETA_DIRECTION
    rng = child_rng(908)
    ratio = DomainClassifierRatio().fit(
        DGP.sample_x(60_000, rng), DGP.sample_x(30_000, rng, beta)
    )
    x = DGP.sample_x(2000, rng)
    truth = DGP.density_ratio(x, beta)
    truth /= DGP.density_ratio(DGP.sample_x(400_000, rng), beta).mean()
    assert np.abs(np.log(ratio(x)) - np.log(truth)).mean() < 0.05


def test_clopper_pearson_tighter_than_hoeffding() -> None:
    for n in (50, 75, 100, 250, 1000, 5000):
        for m in range(0, n // 10 + 1, max(1, n // 100)):
            for delta in (0.01, 0.05, 0.1):
                cp = clopper_pearson_upper(m, n, delta)
                assert m / n < cp < hoeffding_upper(m, n, delta)


def test_clopper_pearson_inverts_the_binomial_tail() -> None:
    """At the bound u, P(Bin(N, u) <= m) = delta: this is the definition of the interval."""
    for m, n, delta in ((0, 50, 0.05), (3, 80, 0.05), (20, 200, 0.01)):
        assert stats.binom.cdf(m, n, clopper_pearson_upper(m, n, delta)) == pytest.approx(delta)
    assert clopper_pearson_upper(7, 7, 0.05) == 1.0


def test_kish_ess_limits() -> None:
    assert kish_effective_sample_size(np.full(40, 2.5)) == pytest.approx(40)
    assert kish_effective_sample_size([0, 0, 5.0]) == pytest.approx(1)
    assert kish_effective_sample_size([0.0, 0.0]) == 0.0


def test_escalation_partition_and_miss_implies_miscoverage() -> None:
    """Every set has one route, and an auto-handled high-acuity case is always uncovered."""
    subsets = np.array(list(product([False, True], repeat=5)))
    routes = route_sets(subsets, (0, 1))
    size, has_high = subsets.sum(1), subsets[:, :2].any(1)
    assert np.array_equal(routes == Route.AUTO, (size == 1) & ~has_high)
    assert np.array_equal(routes == Route.ALERT, has_high)
    assert np.array_equal(routes == Route.ESCALATE, ~has_high & (size != 1))
    assert not subsets[routes == Route.AUTO][:, :2].any()


def test_tuned_softmax_threshold_is_the_smallest_feasible_one() -> None:
    """The plug-in rule meets its level on tuning data, and any lower threshold does not."""
    x, y = DGP.sample(1500, child_rng(920))
    p = misspecified_probs(x)
    high = (0, 1)
    for level in (0.01, 0.05, 0.10, 0.20):
        tau = tune_softmax_threshold(p, y, high, level)
        assert evaluate_routing(route_softmax(p, tau, high), y, high).miss_rate <= level
        lower = float(np.nextafter(tau, 0))
        assert evaluate_routing(route_softmax(p, lower, high), y, high).miss_rate > level


def test_tuned_softmax_threshold_omits_the_finite_sample_correction() -> None:
    """With 25 high-acuity cases at level 0.10 the expected test miss rate is 3/26, not 0.10."""
    rng, n_high, level = child_rng(921), 25, 0.10
    y = np.zeros(n_high, dtype=np.int64)
    misses = []
    for _ in range(4000):
        top = rng.uniform(0.5, 1.0, size=(2, n_high))
        tuning, test = (np.column_stack([1 - t, t]) for t in top)
        tau = tune_softmax_threshold(tuning, y, (0,), level)
        misses.append(evaluate_routing(route_softmax(test, tau, (0,)), y, (0,)).miss_rate)
    se = np.std(misses, ddof=1) / np.sqrt(len(misses))
    assert np.mean(misses) == pytest.approx(3 / 26, abs=4 * se)
    assert np.mean(misses) > level + 4 * se
