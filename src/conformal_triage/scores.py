"""Nonconformity scores and the clinical under-triage loss.

Classes are ordered by acuity: index 0 is the highest acuity, index K-1 the lowest.
All score functions map an ``(N, K)`` probability matrix to an ``(N, K)`` matrix whose
entry ``(i, y)`` is ``s(x_i, y)``.

References
----------
Sadinle, Lei and Wasserman (2019). Least ambiguous set-valued classifiers with bounded
    error levels. JASA.
Romano, Sesia and Candes (2020). Classification with valid and adaptive coverage. NeurIPS.
Angelopoulos, Bates, Malik and Jordan (2021). Uncertainty sets for image classifiers using
    conformal prediction. ICLR.
Angelopoulos, Bates, Fisch, Lei and Schuster (2024). Conformal risk control. ICLR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .quantiles import conformal_quantile

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
ScoreType = Literal["lac", "aps", "raps"]

SIMPLEX_ATOL = 1e-6


def validate_simplex(probs: ArrayLike, atol: float = SIMPLEX_ATOL) -> FloatArray:
    """Check that each row is a probability vector and return it as ``float64``.

    Raises
    ------
    ValueError
        If the array is not 2-D, holds non-finite or negative entries, or has a row whose
        sum differs from one by ``atol`` or more.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError(f"probs must have shape (N, K) with K >= 2, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("probs contain non-finite values")
    if (p < 0).any():
        raise ValueError("probs contain negative values")
    if p.shape[0] and np.abs(p.sum(axis=1) - 1.0).max() >= atol:
        raise ValueError(f"rows of probs must sum to 1 within {atol}")
    return p


def validate_labels(y: ArrayLike, n: int, n_classes: int) -> IntArray:
    """Check that ``y`` holds ``n`` integer labels in ``{0, ..., n_classes - 1}``."""
    labels = np.asarray(y)
    if labels.shape != (n,):
        raise ValueError(f"y must have shape ({n},), got {labels.shape}")
    out = labels.astype(np.int64)
    if not np.array_equal(out, labels):
        raise ValueError("labels must be integers")
    if n and (out.min() < 0 or out.max() >= n_classes):
        raise ValueError(f"labels must lie in [0, {n_classes - 1}]")
    return out


def _uniforms(u: ArrayLike | None, n: int) -> FloatArray:
    """Return the per-sample randomization; ``None`` gives the deterministic score (U = 1)."""
    if u is None:
        return np.ones(n)
    arr = np.asarray(u, dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"u must have shape ({n},), got {arr.shape}")
    if n and (np.isnan(arr).any() or arr.min() < 0 or arr.max() > 1):
        raise ValueError("u must lie in [0, 1]")
    return arr


def label_ranks(probs: FloatArray, rng: np.random.Generator | None = None) -> IntArray:
    r"""1-indexed rank :math:`r_x(y)` of each label in descending probability order.

    Ties are broken by class index (higher acuity first) when ``rng`` is None, and by an
    independent random permutation drawn from ``rng`` otherwise. Both are reproducible.
    """
    n, k = probs.shape
    if rng is None:
        order = np.argsort(-probs, axis=1, kind="stable")
    else:
        order = np.lexsort((rng.random((n, k)), -probs), axis=1)
    ranks = np.empty((n, k), dtype=np.int64)
    np.put_along_axis(ranks, order, np.arange(1, k + 1)[None, :], axis=1)
    return ranks


def lac_scores(probs: ArrayLike) -> FloatArray:
    r"""LAC score :math:`s(x, y) = 1 - \hat p_y(x)` (Sadinle et al., 2019)."""
    return 1.0 - validate_simplex(probs)


def aps_scores(
    probs: ArrayLike,
    u: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    r"""APS score (Romano et al., 2020).

    .. math:: s(x, y; U) = \sum_{j=1}^{r_x(y)-1} \hat p_{\pi_x(j)}(x) + U\,\hat p_y(x).

    Parameters
    ----------
    probs : array_like, shape (N, K)
        Predicted probabilities.
    u : array_like, shape (N,), optional
        Uniform(0, 1) draws, one per sample and shared by all labels of that sample so that
        the induced sets are nested in probability order. ``None`` gives the deterministic
        score, which equals ``U = 1``.
    rng : numpy.random.Generator, optional
        Source of random tie-breaking between equal probabilities; see `label_ranks`.
    """
    return raps_scores(probs, lam=0.0, k_reg=1, u=u, rng=rng)


def raps_scores(
    probs: ArrayLike,
    lam: float,
    k_reg: int,
    u: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    r"""RAPS score (Angelopoulos et al., 2021).

    .. math:: s(x, y; U) = \sum_{j=1}^{r_x(y)-1} \hat p_{\pi_x(j)}(x) + U\,\hat p_y(x)
       + \lambda \max(r_x(y) - k_{reg},\, 0).

    Parameters
    ----------
    probs, u, rng
        As in `aps_scores`.
    lam : float
        Regularization strength, ``lam >= 0``. Zero recovers APS.
    k_reg : int
        Largest rank that is not penalized, in ``{1, ..., K}``.
    """
    p = validate_simplex(probs)
    n, k = p.shape
    if lam < 0 or not np.isfinite(lam):
        raise ValueError(f"lam must be finite and non-negative, got {lam}")
    if not 1 <= k_reg <= k:
        raise ValueError(f"k_reg must lie in [1, {k}], got {k_reg}")
    ranks = label_ranks(p, rng)
    order = np.argsort(ranks, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    before = np.cumsum(sorted_p, axis=1) - sorted_p
    sorted_scores = before + _uniforms(u, n)[:, None] * sorted_p
    sorted_scores += lam * np.maximum(np.arange(1, k + 1) - k_reg, 0)
    return np.take_along_axis(sorted_scores, ranks - 1, axis=1)


@dataclass(frozen=True)
class ScoreFunction:
    """A configured score: maps ``(probs, rng)`` to the ``(N, K)`` score matrix.

    Parameters
    ----------
    score_type : {"lac", "aps", "raps"}
        Score family.
    randomized : bool
        Use the U-randomized APS/RAPS score. Ignored by LAC, which has no randomization.
    lam, k_reg
        RAPS hyperparameters; used only when ``score_type == "raps"``.
    """

    score_type: ScoreType = "lac"
    randomized: bool = False
    lam: float = 0.0
    k_reg: int = 1

    def __post_init__(self) -> None:
        if self.score_type not in ("lac", "aps", "raps"):
            raise ValueError(f"unknown score_type {self.score_type!r}")

    def __call__(self, probs: ArrayLike, rng: np.random.Generator | None = None) -> FloatArray:
        """Evaluate the score for every sample and label."""
        if self.score_type == "lac":
            return lac_scores(probs)
        u: FloatArray | None = None
        if self.randomized:
            if rng is None:
                raise ValueError("a randomized score needs a numpy Generator")
            u = rng.random(size=(np.asarray(probs).shape[0],))
        lam = self.lam if self.score_type == "raps" else 0.0
        k_reg = self.k_reg if self.score_type == "raps" else 1
        return raps_scores(probs, lam=lam, k_reg=k_reg, u=u)


def true_label_scores(scores: FloatArray, y: IntArray) -> FloatArray:
    """Select ``s(x_i, y_i)`` from the full score matrix."""
    return np.asarray(scores[np.arange(y.size), y], dtype=np.float64)


@dataclass(frozen=True)
class RAPSSelection:
    """Outcome of `select_raps_hyperparameters`."""

    lam: float
    k_reg: int
    mean_set_size: float
    coverage: float
    feasible: bool


def select_raps_hyperparameters(
    probs_val: ArrayLike,
    y_val: ArrayLike,
    alpha: float,
    rng: np.random.Generator,
    lam_grid: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5),
    k_reg_grid: tuple[int, ...] | None = None,
    n_repeats: int = 10,
    randomized: bool = True,
) -> RAPSSelection:
    r"""Choose :math:`(\lambda, k_{reg})` on the tuning split ``D_val``.

    Minimizes mean set size subject to empirical coverage at least :math:`1-\alpha`.
    Coverage measured on the points that set the threshold would satisfy the constraint
    automatically, so ``D_val`` is halved ``n_repeats`` times: one half sets the threshold
    and the other measures coverage and size. All candidates share the same halves and the
    same uniforms. If no candidate meets the constraint, the one with the highest coverage
    is returned with ``feasible=False``.

    The caller must pass data disjoint from the calibration and test splits.
    """
    p = validate_simplex(probs_val)
    n, k = p.shape
    y = validate_labels(y_val, n, k)
    if n < 4:
        raise ValueError("need at least 4 validation samples to tune RAPS")
    halves = [rng.permutation(n) for _ in range(n_repeats)]
    uniforms = [rng.random(n) if randomized else None for _ in range(n_repeats)]

    results: list[RAPSSelection] = []
    for lam in lam_grid:
        # Every k_reg gives the same score when lam = 0.
        for k_reg in (1,) if lam == 0 else (k_reg_grid or tuple(range(1, k + 1))):
            sizes, covs = [], []
            for perm, u in zip(halves, uniforms, strict=True):
                s = raps_scores(p, lam, k_reg, u=u)
                fit, ev = perm[: n // 2], perm[n // 2 :]
                q = conformal_quantile(true_label_scores(s[fit], y[fit]), alpha)
                sets = s[ev] <= q
                sizes.append(sets.sum(axis=1).mean())
                covs.append(sets[np.arange(ev.size), y[ev]].mean())
            size, cov = float(np.mean(sizes)), float(np.mean(covs))
            results.append(RAPSSelection(lam, k_reg, size, cov, cov >= 1 - alpha))
    feasible = [r for r in results if r.feasible]
    if feasible:
        return min(feasible, key=lambda r: r.mean_set_size)
    return max(results, key=lambda r: r.coverage)


def default_severity_weights(n_classes: int) -> FloatArray:
    r"""Linear severity weights :math:`w_{sev}(y) = (K - y)/K`, normalized to maximum 1."""
    return (n_classes - np.arange(n_classes, dtype=np.float64)) / n_classes


@dataclass(frozen=True)
class UnderTriageLoss:
    r"""Asymmetric clinical under-triage loss.

    .. math::
       L(\mathcal C, y) = w(y)\,\mathbb I[\min \mathcal C > y]
         + \eta\,\mathbb I[y \notin \mathcal C,\ \min \mathcal C \le y],
       \qquad L(\emptyset, y) = w(y).

    Conformal risk control needs the loss to be non-increasing as the set grows. Adding a
    label more urgent than ``y`` can turn an under-triage error of cost ``w(y)`` into an
    over-triage miss of cost ``eta``, so monotonicity holds if and only if
    ``eta <= w(y)`` for every ``y >= 1``. The constructor enforces ``eta <= min_y w(y)``;
    the range ``[0, 0.25]`` alone is not sufficient. See THEORY.md, Section 4.

    Parameters
    ----------
    severity_weights : array_like, shape (K,)
        Strictly decreasing positive weights.
    eta : float
        Cost of a safe over-triage miss, in ``[0, 0.25]``.
    """

    severity_weights: FloatArray
    eta: float = 0.1
    bound: float = field(init=False)

    def __post_init__(self) -> None:
        w = np.asarray(self.severity_weights, dtype=np.float64)
        if w.ndim != 1 or w.size < 2 or not np.isfinite(w).all():
            raise ValueError("severity_weights must be a finite vector of length K >= 2")
        if (np.diff(w) >= 0).any() or w[-1] <= 0:
            raise ValueError("severity_weights must be strictly decreasing and positive")
        if not 0 <= self.eta <= 0.25:
            raise ValueError(f"eta must lie in [0, 0.25], got {self.eta}")
        if self.eta > w[-1]:
            raise ValueError(
                f"eta={self.eta} exceeds the smallest severity weight {w[-1]}; "
                "the loss would not be monotone in the prediction set"
            )
        object.__setattr__(self, "severity_weights", w)
        object.__setattr__(self, "bound", float(w[0]))

    @classmethod
    def default(cls, n_classes: int, eta: float = 0.1) -> UnderTriageLoss:
        """Loss with linear severity weights from `default_severity_weights`."""
        return cls(default_severity_weights(n_classes), eta)

    def __call__(self, sets: BoolArray, y: ArrayLike) -> FloatArray:
        """Evaluate the loss for boolean membership matrix ``sets`` of shape (N, K)."""
        sets = np.asarray(sets, dtype=bool)
        n, k = sets.shape
        if k != self.severity_weights.size:
            raise ValueError(f"expected {self.severity_weights.size} classes, got {k}")
        labels = validate_labels(y, n, k)
        # argmax gives the most urgent included class; K marks an empty set (counted as under).
        most_urgent = np.where(sets.any(axis=1), sets.argmax(axis=1), k)
        under = most_urgent > labels
        missed = ~sets[np.arange(n), labels]
        w = self.severity_weights[labels]
        return np.where(under, w, np.where(missed, self.eta, 0.0))
