r"""Clinician-in-the-loop routing of prediction sets.

Given a set :math:`\mathcal C(x)` and the high-acuity classes :math:`\mathcal H`, rules are
applied in this order, so that every case has exactly one route:

1. ALERT if :math:`\mathcal C(x) \cap \mathcal H \neq \emptyset`;
2. AUTO if :math:`|\mathcal C(x)| = 1`;
3. ESCALATE otherwise (:math:`|\mathcal C(x)| > 1` or :math:`= 0`).

A high-acuity patient is *undetected* when routed to AUTO; ALERT and ESCALATE both reach a
physician. If the sets satisfy the Mondrian guarantee at level :math:`\alpha_y`, then
:math:`P(\mathrm{AUTO} \mid Y = y) \le \alpha_y` for every :math:`y \in \mathcal H`, because
AUTO sets contain no high-acuity label. See THEORY.md, Section 6.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from .bounds import clopper_pearson_upper
from .quantiles import allowed_errors
from .scores import BoolArray, FloatArray, IntArray


class Route(IntEnum):
    """Routing decisions."""

    AUTO = 0
    ALERT = 1
    ESCALATE = 2


def _high_acuity_mask(high_acuity: Sequence[int], n_classes: int) -> BoolArray:
    idx = sorted(set(high_acuity))
    if not idx or idx[0] < 0 or idx[-1] >= n_classes or len(idx) == n_classes:
        raise ValueError(f"high_acuity must be a non-empty proper subset of 0..{n_classes - 1}")
    mask = np.zeros(n_classes, dtype=bool)
    mask[idx] = True
    return mask


def route_sets(sets: BoolArray, high_acuity: Sequence[int]) -> NDArray[np.int64]:
    """Apply the escalation policy to a membership matrix of shape (N, K)."""
    mask = _high_acuity_mask(high_acuity, sets.shape[1])
    alert = (sets & mask).any(axis=1)
    single = sets.sum(axis=1) == 1
    return np.where(alert, Route.ALERT, np.where(single, Route.AUTO, Route.ESCALATE)).astype(
        np.int64
    )


def route_softmax(
    probs: FloatArray, tau: float, high_acuity: Sequence[int]
) -> NDArray[np.int64]:
    r"""Baseline without a guarantee: AUTO if :math:`\max_y \hat p_y \ge \tau` and the argmax
    is not high acuity, ALERT if the argmax is high acuity, ESCALATE otherwise."""
    mask = _high_acuity_mask(high_acuity, probs.shape[1])
    alert = mask[probs.argmax(axis=1)]
    confident = probs.max(axis=1) >= tau
    return np.where(
        alert, Route.ALERT, np.where(confident, Route.AUTO, Route.ESCALATE)
    ).astype(np.int64)


def tune_softmax_threshold(
    probs: FloatArray, y: IntArray, high_acuity: Sequence[int], level: float
) -> float:
    r"""Smallest threshold whose empirical miss rate on held-out data is at most ``level``.

    With :math:`n_{\mathcal H}` high-acuity tuning cases, a case is missed at threshold
    :math:`\tau` when its argmax is not high acuity and its top probability is at least
    :math:`\tau`. The returned value lies just above the :math:`(m+1)`-th largest such
    probability, :math:`m = \lfloor \mathrm{level} \cdot n_{\mathcal H} \rfloor`, or is 0 if
    there are at most :math:`m` of them. It may exceed 1, in which case nothing is automated.

    This is a plug-in rule: it equates the empirical and the true miss rate. Its expected miss
    rate on new data can exceed ``level``, because it omits the :math:`+1` correction of
    conformal calibration. The data passed here must be disjoint from the evaluation data.

    Parameters
    ----------
    probs, y : ndarray
        Class probabilities (N, K) and labels (N,) of the tuning split.
    high_acuity : sequence of int
        High-acuity classes :math:`\mathcal H`.
    level : float
        Tolerated empirical miss rate in (0, 1).
    """
    mask = _high_acuity_mask(high_acuity, probs.shape[1])
    is_high = mask[y]
    if not is_high.any():
        raise ValueError("tuning data contain no high-acuity case")
    at_risk = is_high & ~mask[probs.argmax(axis=1)]
    confidence = np.sort(probs[at_risk].max(axis=1))[::-1]
    allowed = allowed_errors(int(is_high.sum()), level)
    if confidence.size <= allowed:
        return 0.0
    return float(np.nextafter(confidence[allowed], np.inf))


@dataclass(frozen=True)
class RoutingMetrics:
    """Workload and safety of a routing policy on one i.i.d. evaluation split.

    ``miss_rate`` is the fraction of high-acuity patients routed to AUTO; ``miss_ucb`` is its
    one-sided Clopper-Pearson upper bound.
    """

    n: int
    n_high: int
    n_missed: int
    auto_rate: float
    alert_rate: float
    escalate_rate: float
    miss_rate: float
    miss_ucb: float


def evaluate_routing(
    routes: NDArray[np.int64], y: IntArray, high_acuity: Sequence[int], delta: float = 0.05
) -> RoutingMetrics:
    """Compute workload and the undetected high-acuity miss rate."""
    is_high = np.isin(y, sorted(set(high_acuity)))
    n_high = int(is_high.sum())
    missed = int(np.sum(is_high & (routes == Route.AUTO)))
    return RoutingMetrics(
        n=int(y.size),
        n_high=n_high,
        n_missed=missed,
        auto_rate=float(np.mean(routes == Route.AUTO)),
        alert_rate=float(np.mean(routes == Route.ALERT)),
        escalate_rate=float(np.mean(routes == Route.ESCALATE)),
        miss_rate=missed / n_high if n_high else float("nan"),
        miss_ucb=clopper_pearson_upper(missed, n_high, delta) if n_high else 1.0,
    )


def pareto_front(auto_rate: FloatArray, miss_rate: FloatArray) -> BoolArray:
    """Mark points not dominated in (higher automation, lower miss rate)."""
    a, m = np.asarray(auto_rate, dtype=float), np.asarray(miss_rate, dtype=float)
    at_least = (a[None, :] >= a[:, None]) & (m[None, :] <= m[:, None])
    strictly = (a[None, :] > a[:, None]) | (m[None, :] < m[:, None])
    return np.asarray(~(at_least & strictly).any(axis=1))
