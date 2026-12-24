"""Evaluate exported triage probabilities with Mondrian conformal sets.

Optional interface for predictions produced outside this repository, for example a scenario
evaluation exported by HealStation AI. The repository contains no HealStation data and
reports no HealStation results.

Input: a CSV with a header, or a JSON list of objects, with the fields

    case_id, true_acuity, prob_0, ..., prob_{K-1}, subgroup (optional)

where class 0 is the highest acuity. Pass ``--label-base 1`` if acuity is coded 1..K. Rows are
split at random into calibration and evaluation halves, or a separate ``--calibration`` file
can be given. The base model must not have been trained or tuned on any of these rows.

Example
-------
python adapters/healstation_adapter.py --input export.csv --alpha 0.1 --high-acuity 0 1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from conformal_triage.bounds import clopper_pearson_upper, hoeffding_upper, set_diagnostics
from conformal_triage.escalation import Route, evaluate_routing, route_sets
from conformal_triage.predictors import MondrianConformalPredictor
from conformal_triage.quantiles import min_calibration_size
from conformal_triage.scores import (
    FloatArray,
    IntArray,
    ScoreFunction,
    validate_labels,
    validate_simplex,
)


@dataclass(frozen=True)
class Export:
    """Parsed input file."""

    case_ids: list[str]
    y: IntArray
    probs: FloatArray
    subgroup: list[str]

    def take(self, idx: IntArray) -> Export:
        """Select rows."""
        return Export([self.case_ids[i] for i in idx], self.y[idx], self.probs[idx],
                      [self.subgroup[i] for i in idx])


def read_export(path: Path, label_base: int = 0, renormalize: bool = False) -> Export:
    """Read a CSV or JSON export and validate labels and probabilities."""
    if path.suffix.lower() == ".json":
        rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no rows")
    k = 0
    while f"prob_{k}" in rows[0]:
        k += 1
    if k < 2:
        raise ValueError("expected columns prob_0, prob_1, ...")
    probs = np.array([[float(r[f"prob_{c}"]) for c in range(k)] for r in rows])
    if renormalize:
        probs = probs / probs.sum(axis=1, keepdims=True)
    y = np.array([int(r["true_acuity"]) - label_base for r in rows])
    return Export(
        [str(r.get("case_id", i)) for i, r in enumerate(rows)],
        validate_labels(y, len(rows), k),
        validate_simplex(probs),
        [str(r.get("subgroup") or "all") for r in rows],
    )


def evaluate(
    cal: Export, test: Export, alpha: float | dict[int, float], high_acuity: list[int],
    score_type: str, delta: float, rng: np.random.Generator,
) -> dict[str, Any]:
    """Calibrate Mondrian thresholds on ``cal`` and report sets, bounds and routing on ``test``."""
    k = cal.probs.shape[1]
    if test.probs.shape[1] != k:
        raise ValueError("calibration and evaluation files have different numbers of classes")
    score = ScoreFunction(score_type, randomized=score_type == "aps")  # type: ignore[arg-type]
    cp = MondrianConformalPredictor(alpha, score, rng).calibrate(cal.probs, cal.y)
    sets = cp.predict(test.probs)
    routes = route_sets(sets, high_acuity)
    missed = ~sets[np.arange(test.y.size), test.y]

    def bounds(mask: np.ndarray) -> dict[str, float | int]:
        m, n = int(missed[mask].sum()), int(mask.sum())
        return {"n": n, "miscovered": m, "rate": m / n,
                "clopper_pearson_ucb": clopper_pearson_upper(m, n, delta),
                "hoeffding_ucb": hoeffding_upper(m, n, delta)}

    groups = np.array(test.subgroup)
    alpha_marginal = float(np.dot(np.bincount(cal.y, minlength=k) / cal.y.size, cp.alphas_))
    return {
        "n_calibration": int(cal.y.size), "n_evaluation": int(test.y.size), "delta": delta,
        "classes": [
            {"class": c, "alpha": float(cp.alphas_[c]), "n_calibration": int(cp.class_counts_[c]),
             "n_required": min_calibration_size(float(cp.alphas_[c])),
             "saturated": bool(cp.saturated_[c]),
             "threshold": float(cp.thresholds_[c]) if np.isfinite(cp.thresholds_[c]) else "inf",
             "miscoverage": bounds(test.y == c) if (test.y == c).any() else None}
            for c in range(k)
        ],
        "miscoverage": bounds(np.ones(test.y.size, dtype=bool)),
        "subgroups": {g: bounds(groups == g) for g in sorted(set(test.subgroup))},
        "diagnostics": {
            key: [None if np.isnan(v) else v for v in val] if isinstance(val, list) else val
            for key, val in set_diagnostics(sets, test.y, cp.alphas_, alpha_marginal).items()
        },
        "routing": {key: None if isinstance(val, float) and np.isnan(val) else val
                    for key, val in asdict(evaluate_routing(routes, test.y, high_acuity,
                                                            delta)).items()},
        "cases": [
            {"case_id": cid, "set": np.flatnonzero(row).tolist(), "route": Route(r).name}
            for cid, row, r in zip(test.case_ids, sets, routes, strict=True)
        ],
    }


def parse_alpha_per_class(items: list[str]) -> dict[int, float]:
    """Parse ``0:0.02 1:0.05 ...``."""
    return {int(c): float(a) for c, a in (item.split(":") for item in items)}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="CSV or JSON export")
    parser.add_argument("--calibration", type=Path, help="separate calibration export")
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--alpha-per-class", nargs="+", metavar="CLASS:ALPHA",
                        help="for example 0:0.02 1:0.05 2:0.10; overrides --alpha")
    parser.add_argument("--high-acuity", type=int, nargs="+", default=[0])
    parser.add_argument("--score", choices=("lac", "aps"), default="lac")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--label-base", type=int, choices=(0, 1), default=0)
    parser.add_argument("--renormalize", action="store_true",
                        help="rescale rows to sum to 1 (for exports rounded to few digits)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    data = read_export(args.input, args.label_base, args.renormalize)
    if args.calibration:
        cal, test = read_export(args.calibration, args.label_base, args.renormalize), data
        if set(cal.case_ids) & set(test.case_ids):
            parser.error("calibration and evaluation files share case_id values")
    else:
        order = rng.permutation(data.y.size)
        n_cal = int(round(args.calibration_fraction * order.size))
        if not 0 < n_cal < order.size:
            parser.error("--calibration-fraction leaves one of the splits empty")
        cal, test = data.take(order[:n_cal]), data.take(order[n_cal:])
    alpha = parse_alpha_per_class(args.alpha_per_class) if args.alpha_per_class else args.alpha
    report = evaluate(cal, test, alpha, args.high_acuity, args.score, args.delta, rng)
    text = json.dumps(report, indent=1) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
