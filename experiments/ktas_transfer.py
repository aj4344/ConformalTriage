"""Real emergency patients, move to another hospital: docs/PROTOCOL.md section 7D.

In each split the source hospital alone gives the training, validation, calibration and home
test parts. Every patient of the other hospital is a target patient. Target labels are used in
one place only: the declared recalibration sample, which is removed from the evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common import (
    ALPHA,
    N_TRIALS,
    OKABE_ITO,
    SPECS,
    STREAM_TRANSFER,
    child_rng,
    fit_ktas_model,
    parallel,
    save_figure,
    save_results,
    set_style,
    summarize_records,
    trial_dataset,
)
from ktas_internal import (
    HIGH,
    KEY,
    N_BOOTSTRAP,
    bootstrap_weights,
    group_mean,
    interval,
    patient_rates,
    reader_metrics,
)

from conformal_triage.bounds import class_conditional_coverage
from conformal_triage.data import Dataset, SplitIndices, make_splits
from conformal_triage.predictors import (
    DomainClassifierRatio,
    MondrianConformalPredictor,
    SplitConformalPredictor,
    WeightedMondrianConformalPredictor,
    WeightedShiftConformalPredictor,
)

DIRECTIONS = {"1_to_2": (1, 2), "2_to_1": (2, 1)}
MAX_WEIGHT = 10.0
RECALIBRATION_SIZES = (25, 50, 100, 200)
MIN_COVERAGE, MIN_FINITE, LOW_COVERAGE = 0.88, 0.95, 0.80


@dataclass(frozen=True)
class TransferSplit:
    """Row numbers of one transfer trial.

    ``home`` divides the source hospital only. ``target`` holds every row of the other
    hospital in random order; the first n form the recalibration sample of size n.
    """

    home: SplitIndices
    target: np.ndarray

    def recalibration(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Recalibration sample of size ``n`` and the remaining target patients."""
        return self.target[:n], self.target[n:]


def transfer_split(data: Dataset, direction: str, trial: int) -> TransferSplit:
    """Split the source hospital and shuffle the target hospital."""
    assert data.hospital is not None
    source, target = DIRECTIONS[direction]
    rng = child_rng(STREAM_TRANSFER, source, trial)
    rows = np.flatnonzero(data.hospital == source)
    local = make_splits(data.y[rows], rng, SPECS[KEY].fractions)
    home = SplitIndices(*(rows[idx] for idx in local.as_dict().values()))
    return TransferSplit(home, rng.permutation(np.flatnonzero(data.hospital == target)))


def set_metrics(sets: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Coverage, size and how many patients are sent to the high-acuity stream."""
    by_class = class_conditional_coverage(sets, y)
    return {
        "coverage": float(sets[np.arange(y.size), y].mean()),
        "class_coverage": [float(c) for c in by_class],
        "mean_size": float(sets.sum(axis=1).mean()),
        "contains_high": float(sets[:, HIGH].mean()),
    }


def one_trial(direction: str, trial: int) -> dict[str, Any]:
    raw, _ = trial_dataset(KEY, 0)
    split = transfer_split(raw, direction, trial)
    home = split.home
    data, clf = fit_ktas_model(raw, home)
    p, y, x = clf.predict_proba(data.x), data.y, data.x
    cal, test, target = home.cal, home.test, split.target
    argmax = np.eye(data.n_classes, dtype=bool)[p.argmax(axis=1)]

    out: dict[str, Any] = {"home": {}, "transfer": {}, "recalibration": {}}
    for place, rows in (("home", test), ("transfer", target)):
        out[place]["argmax"] = {**set_metrics(argmax[rows], y[rows]),
                                **reader_metrics(p[rows].argmax(axis=1), y[rows],
                                                 data.n_classes)}
    lac = SplitConformalPredictor(ALPHA).calibrate(p[cal], y[cal])
    mondrian = MondrianConformalPredictor(ALPHA).calibrate(p[cal], y[cal])
    sets = {place: mondrian.predict(p[rows]) for place, rows in
            (("home", test), ("transfer", target))}
    for place, rows in (("home", test), ("transfer", target)):
        out[place]["lac"] = set_metrics(lac.predict(p[rows]), y[rows])
        out[place]["mondrian"] = {**set_metrics(sets[place], y[rows]),
                                  "infinite_rate": float(np.isinf(mondrian.thresholds_[HIGH]))}

    ratio = DomainClassifierRatio().fit(x[cal], x[target])
    ratios = {"": ratio, "_capped": lambda v: np.minimum(ratio(v), MAX_WEIGHT)}
    for suffix, w in ratios.items():
        marginal = WeightedShiftConformalPredictor(ALPHA, w).calibrate(p[cal], y[cal], x[cal])
        s = marginal.predict(p[target], x[target])
        out["transfer"][f"weighted{suffix}"] = {
            **set_metrics(s, y[target]),
            "infinite_rate": float(np.isinf(marginal.thresholds_).mean()),
            "ess_fraction": marginal.n_eff_ / cal.size,
        }
        by_class = WeightedMondrianConformalPredictor(ALPHA, w).calibrate(
            p[cal], y[cal], x[cal])
        s = by_class.predict(p[target], x[target])
        out["transfer"][f"weighted_mondrian{suffix}"] = {
            **set_metrics(s, y[target]),
            "infinite_rate": float(np.isinf(by_class.thresholds_[:, HIGH]).mean()),
            "ess_high": float(by_class.class_n_eff_[HIGH]),
            "ess_fraction": by_class.n_eff_ / cal.size,
        }

    for n in RECALIBRATION_SIZES:
        sample, rest = split.recalibration(n)
        cp = MondrianConformalPredictor(ALPHA).calibrate(p[sample], y[sample])
        m = set_metrics(cp.predict(p[rest]), y[rest])
        out["recalibration"][str(n)] = {
            **m, "finite": float(np.isfinite(cp.thresholds_[HIGH])),
            "low_coverage": float(m["class_coverage"][HIGH] < LOW_COVERAGE),
            "n_high_in_sample": float((y[sample] == HIGH).sum()),
        }
    out["patients"] = {
        "home": {"row": test, "covered": sets["home"][:, HIGH].astype(float)},
        "transfer": {"row": target, "covered": sets["transfer"][:, HIGH].astype(float)},
    }
    out["n_high_calibration"] = float((y[cal] == HIGH).sum())
    return out


def high_coverage_intervals(trials: list[dict[str, Any]], y: np.ndarray, hospital: np.ndarray,
                            direction: str) -> dict[str, Any]:
    """Patient bootstrap of Mondrian high-acuity coverage at home, after transfer, and the drop.

    The two hospitals hold different people, so they are resampled independently.
    """
    draws, point = {}, {}
    sites = dict(zip(("home", "transfer"), DIRECTIONS[direction], strict=True))
    for place, site in sites.items():
        rows = np.flatnonzero(hospital == site)
        local = np.full(y.size, -1)
        local[rows] = np.arange(rows.size)
        records = [{"row": local[t["patients"][place]["row"]],
                    "covered": t["patients"][place]["covered"]} for t in trials]
        covered = patient_rates(records, rows.size)["covered"]
        high = y[rows] == HIGH
        point[place] = float(covered[high].mean())
        stream = 10 * site + (place == "transfer")
        draws[place] = group_mean(covered, high, bootstrap_weights(rows.size, stream))
    diff = interval(point["transfer"] - point["home"], draws["transfer"] - draws["home"])
    return {**{k: interval(point[k], draws[k]) for k in sites}, "difference": diff,
            "difference_excludes_zero": bool(diff["low"] > 0 or diff["high"] < 0)}


def run() -> dict[str, Any]:
    data, _ = trial_dataset(KEY, 0)
    assert data.hospital is not None
    results: dict[str, Any] = {}
    for direction, (source, target) in DIRECTIONS.items():
        trials = parallel(one_trial, [(direction, t) for t in range(N_TRIALS)])
        recal = {}
        for n in map(str, RECALIBRATION_SIZES):
            r = summarize_records([t["recalibration"][n] for t in trials])
            r["restores"] = bool(r["class_coverage"][HIGH]["mean"] >= MIN_COVERAGE
                                 and r["finite"]["mean"] >= MIN_FINITE)
            recal[n] = r
        enough = [int(n) for n, r in recal.items() if r["restores"]]
        results[direction] = {
            "source": source, "target": target,
            "n_source": int((data.hospital == source).sum()),
            "n_target": int((data.hospital == target).sum()),
            **{place: {m: summarize_records([t[place][m] for t in trials])
                       for m in trials[0][place]} for place in ("home", "transfer")},
            "n_high_calibration": float(np.mean([t["n_high_calibration"] for t in trials])),
            "high_coverage_patients": high_coverage_intervals(trials, data.y, data.hospital,
                                                              direction),
            "recalibration": recal,
            "smallest_restoring_size": min(enough) if enough else None,
        }
    config = {"trials": N_TRIALS, "alpha": ALPHA, "max_weight": MAX_WEIGHT,
              "recalibration_sizes": RECALIBRATION_SIZES, "bootstrap": N_BOOTSTRAP,
              "min_coverage": MIN_COVERAGE, "min_finite": MIN_FINITE,
              "low_coverage": LOW_COVERAGE}
    out = save_results("ktas_transfer", config, results)
    plot(out)
    return out


def plot(results: dict[str, Any]) -> None:
    set_style()
    styles = {"1_to_2": ("blue", "o"), "2_to_1": ("vermillion", "s")}
    columns = (("home", "mondrian", "Mondrian,\nhome"), ("transfer", "argmax", "Argmax"),
               ("transfer", "lac", "Marginal\nLAC"), ("transfer", "mondrian", "Mondrian"),
               ("transfer", "weighted_mondrian", "Weighted\nMondrian"),
               ("transfer", "weighted_mondrian_capped", "Weighted\nMondrian,\ncapped"))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(9.4, 3.1),
                                     gridspec_kw={"width_ratios": [1.9, 1, 1]})
    for shift, (direction, res) in zip((-0.12, 0.12), results.items(), strict=True):
        color, marker = styles[direction]
        label = f"Hospital {res['source']} to {res['target']}"
        cells = [res[place][m]["class_coverage"][HIGH] for place, m, _ in columns]
        ax.errorbar(np.arange(len(columns)) + shift, [c["mean"] for c in cells],
                    yerr=[c["std"] for c in cells], fmt=marker, color=OKABE_ITO[color],
                    elinewidth=1.0, markersize=5.5, label=label)
        for i, (place, m, _) in enumerate(columns):
            if res[place][m].get("infinite_rate", {"mean": 0.0})["mean"] > 1 - MIN_FINITE:
                ax.plot(i + shift, cells[i]["mean"], marker=marker, markersize=5.5,
                        color=OKABE_ITO[color], markerfacecolor="white", zorder=5)
        sizes = [int(n) for n in res["recalibration"]]
        steps = np.arange(len(sizes) + 1)
        ys = [res["transfer"]["mondrian"], *res["recalibration"].values()]
        finite = [True] + [r["finite"]["mean"] >= MIN_FINITE
                           for r in res["recalibration"].values()]
        for panel, values in ((bx, [r["class_coverage"][HIGH]["mean"] for r in ys]),
                              (cx, [r["contains_high"]["mean"] for r in ys])):
            panel.plot(steps, values, color=OKABE_ITO[color], linewidth=1.4)
            for s, v, ok in zip(steps, values, finite, strict=True):
                panel.plot(s, v, marker=marker, markersize=6, color=OKABE_ITO[color],
                           markerfacecolor=OKABE_ITO[color] if ok else "white")
            panel.set_xticks(steps, ["none", *map(str, sizes)])
            panel.set_xlabel("Labelled patients from the new hospital")
    ax.axvline(0.5, color="black", linewidth=0.7)
    ax.set_xticks(range(len(columns)), [c[2] for c in columns], fontsize=7.5)
    ax.set_title("(a) High-acuity coverage, no target labels")
    ax.set_ylabel("Share of high-acuity patients covered")
    bx.set_title("(b) After recalibration")
    cx.set_title("(c) Share of all patients flagged high")
    for panel in (ax, bx):
        panel.axhline(1 - ALPHA, color="black", linestyle="--", linewidth=1.0,
                      label=r"$1-\alpha = 0.90$")
        panel.set_ylim(0, 1.03)
    cx.set_ylim(0, 1.03)
    ax.grid(axis="x", visible=False)
    bx.plot([], [], marker="o", linestyle="", color=OKABE_ITO["grey"], markerfacecolor="white",
            label="High-class threshold infinite in over 5% of cases")
    handles, labels = ax.get_legend_handles_labels()
    extra = bx.get_legend_handles_labels()
    fig.legend(handles + extra[0][1:], labels + extra[1][1:], loc="outside lower center", ncol=4)
    save_figure(fig, "ktas_fig2_transfer")


if __name__ == "__main__":
    run()
