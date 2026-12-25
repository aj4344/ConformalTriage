"""Leakage and split checks of the emergency-patient study, and weighted Mondrian validity."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import common  # noqa: E402
import ktas_internal  # noqa: E402
import ktas_transfer  # noqa: E402

from conformal_triage.data import ClinicalShiftDGP  # noqa: E402
from conformal_triage.models import TriageFeaturizer, fit_classifier  # noqa: E402
from conformal_triage.predictors import (  # noqa: E402
    MondrianConformalPredictor,
    WeightedMondrianConformalPredictor,
)


def test_text_vocabulary_is_fitted_on_training_rows_only() -> None:
    """A word planted outside the training rows never becomes an input."""
    data, sp = common.trial_dataset("ktas3", 0)
    assert data.text is not None
    text = list(data.text)
    for rows, word in ((sp.val, "plantedval"), (sp.cal, "plantedcal"), (sp.test, "plantedtest"),
                       (sp.train, "plantedtrain")):
        for i in rows:
            text[i] += f" {word}"
    words = np.array(text, dtype=object)
    vectorizer = TriageFeaturizer().fit(data.x[sp.train], words[sp.train]).vectorizer_
    assert vectorizer is not None
    vocabulary = set(vectorizer.vocabulary_)
    assert "plantedtrain" in vocabulary
    assert not {w for w in vocabulary if w.split()[-1] in
                {"plantedval", "plantedcal", "plantedtest"}}


def test_model_ignores_calibration_and_test_rows() -> None:
    """Corrupting inputs, text and labels of D_cal and D_test leaves the fitted model as it is."""
    data, sp = common.trial_dataset("ktas3", 1)
    assert data.text is not None
    hidden = np.concatenate([sp.cal, sp.test])
    x, y, text = data.x.copy(), data.y.copy(), list(data.text)
    x[hidden] = 1e3
    y[hidden] = 0
    for i in hidden:
        text[i] = "corrupted corrupted"
    clean, clf = common.fit_ktas_model(data, sp)
    _, other = common.fit_ktas_model(replace(data, x=x, y=y, text=tuple(text)), sp)
    p = clf.predict_proba(clean.x[sp.val])
    assert other.penalty_c == clf.penalty_c
    np.testing.assert_array_equal(other.predict_proba(clean.x[sp.val]), p)


def test_featurizer_fills_and_scales_from_training_rows() -> None:
    x = np.array([[1.0, 5.0], [3.0, 5.0], [np.nan, 5.0]])
    f = TriageFeaturizer().fit(x)
    np.testing.assert_allclose(f.median_, [2.0, 5.0])
    z = f.transform(np.array([[np.nan, 5.0], [1e6, 6.0]]))
    np.testing.assert_allclose(z[0], [0.0, 0.0])
    np.testing.assert_allclose(f.median_, [2.0, 5.0])
    assert z[1, 1] == pytest.approx(1.0)  # constant training column: centred, not rescaled


@pytest.mark.parametrize("direction", ["1_to_2", "2_to_1"])
def test_transfer_splits_never_mix_hospitals(direction: str) -> None:
    """Only the declared recalibration sample crosses over, and it is not evaluated."""
    data, _ = common.trial_dataset("ktas3", 0)
    assert data.hospital is not None
    source, target = ktas_transfer.DIRECTIONS[direction]
    for trial in range(20):
        split = ktas_transfer.transfer_split(data, direction, trial)
        used = np.concatenate(list(split.home.as_dict().values()))
        assert set(data.hospital[used]) == {source}
        assert np.array_equal(np.sort(used), np.flatnonzero(data.hospital == source))
        assert np.array_equal(np.sort(split.target), np.flatnonzero(data.hospital == target))
        previous: set[int] = set()
        for n in ktas_transfer.RECALIBRATION_SIZES:
            sample, rest = split.recalibration(n)
            assert sample.size == n and not np.intersect1d(sample, rest).size
            assert sample.size + rest.size == split.target.size
            assert previous <= set(sample.tolist())
            previous = set(sample.tolist())


def test_weighted_mondrian_with_equal_weights_is_mondrian() -> None:
    rng = np.random.default_rng(0)
    p, y = rng.dirichlet(np.ones(3), 300), rng.integers(0, 3, 300)
    q = rng.dirichlet(np.ones(3), 100)
    x, z = np.zeros((300, 1)), np.zeros((100, 1))
    weighted = WeightedMondrianConformalPredictor(0.1, lambda v: np.full(len(v), 7.0))
    sets = weighted.calibrate(p, y, x).predict(q, z)
    plain = MondrianConformalPredictor(0.1).calibrate(p, y)
    np.testing.assert_array_equal(sets, plain.predict(q))
    np.testing.assert_allclose(weighted.class_n_eff_, np.bincount(y))


def test_weighted_mondrian_restores_class_coverage_under_covariate_shift() -> None:
    """With the exact ratio every class keeps its coverage; unweighted Mondrian loses it."""
    dgp, alpha = ClinicalShiftDGP(), 0.10
    direction = np.zeros(dgp.sample(1, np.random.default_rng(0))[0].shape[1])
    direction[0] = 1.2  # age, which drives the label noise
    weighted, plain = [], []
    for trial in range(120):
        rng = np.random.default_rng([11, trial])
        x_tr, y_tr = dgp.sample(1500, rng)
        x_ca, y_ca = dgp.sample(1500, rng)
        x_te, y_te = dgp.sample(3000, rng, direction)
        model = fit_classifier("logistic", x_tr[:1200], y_tr[:1200], x_tr[1200:], y_tr[1200:], 5)
        p_ca, p_te = model.predict_proba(x_ca), model.predict_proba(x_te)
        w = WeightedMondrianConformalPredictor(alpha, lambda v: dgp.density_ratio(v, direction))
        sets = w.calibrate(p_ca, y_ca, x_ca).predict(p_te, x_te)
        base = MondrianConformalPredictor(alpha).calibrate(p_ca, y_ca).predict(p_te)
        weighted.append([sets[y_te == c, c].mean() for c in range(5)])
        plain.append([base[y_te == c, c].mean() for c in range(5)])
    w_mean, p_mean = np.mean(weighted, axis=0), np.mean(plain, axis=0)
    se = np.std(weighted, axis=0, ddof=1) / np.sqrt(len(weighted))
    assert (w_mean >= 1 - alpha - 3 * se).all(), w_mean
    assert p_mean.min() < 1 - alpha - 0.03, p_mean


def test_flag_top_and_patient_rates() -> None:
    np.testing.assert_array_equal(ktas_internal.flag_top(np.array([0.2, 0.9, 0.9, 0.1]), 2),
                                  [False, True, True, False])
    trials = [{"row": np.array([0, 1]), "v": np.array([1.0, 0.0])},
              {"row": np.array([1, 2]), "v": np.array([1.0, 1.0])}]
    np.testing.assert_allclose(ktas_internal.patient_rates(trials, 3)["v"], [1.0, 0.5, 1.0])
