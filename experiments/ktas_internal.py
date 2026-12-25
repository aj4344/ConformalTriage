"""Real emergency patients, all visits pooled: docs/PROTOCOL.md sections 7A, 7B, 7C and 7E.

A  base models with and without the chief complaint;
B  coverage at error rate 0.10 with three and with five levels;
C  experiments 3 and 5 on this dataset;
E  comparison with the triage nurse, and the second-reader test.

Repeated splits reuse the same 1,267 patients. The spread across splits is therefore not the
uncertainty for new patients. Intervals are bootstrapped over patients: each patient's outcome
is first averaged over the splits in which the patient is in the test part.
"""

from __future__ import annotations

from typing import Any

import exp2_marginal_vs_mondrian as exp2
import exp3_conformal_risk_control as exp3
import exp5_escalation_pareto as exp5
import numpy as np
from common import (
    ALPHA,
    KTAS_LEVELS,
    N_TRIALS,
    SPECS,
    STREAM_BOOTSTRAP,
    child_rng,
    fit_ktas_model,
    method_rng,
    parallel,
    prepare_trial,
    save_results,
    summarize_records,
    trial_dataset,
)
from sklearn.metrics import f1_score

from conformal_triage.bounds import expected_calibration_error
from conformal_triage.escalation import Route, route_sets, route_softmax, tune_softmax_threshold
from conformal_triage.models import C_GRID
from conformal_triage.predictors import MondrianConformalPredictor
from conformal_triage.quantiles import min_calibration_size
from conformal_triage.scores import ScoreFunction

KEY = "ktas3"
HIGH = 0  # class index of "high" with three levels
N_BOOTSTRAP = 10_000
RULES = ("mondrian_lac", "mondrian_aps", "top_risk", "top_risk_aps_count", "random",
         "random_aps_count")
APS = ScoreFunction("aps", randomized=True)


def reader_metrics(predicted: np.ndarray, y: np.ndarray, n_classes: int) -> dict[str, float]:
    """Accuracy, macro-F1 and the share of high-acuity patients not placed in the high class."""
    return {
        "accuracy": float(np.mean(predicted == y)),
        "macro_f1": float(f1_score(y, predicted, labels=range(n_classes), average="macro",
                                   zero_division=0)),
        "missed_high": float(np.mean(predicted[y == HIGH] != HIGH)),
    }


def base_trial(trial: int) -> dict[str, dict[str, float]]:
    """Section 7A, and the nurse on the same test patients (section 7E)."""
    data, sp = trial_dataset(KEY, trial)
    assert data.nurse is not None
    y = data.y[sp.test]
    out = {"nurse": reader_metrics(data.nurse[sp.test], y, data.n_classes)}
    for name, use_text in (("structured", False), ("structured_text", True)):
        inputs, clf = fit_ktas_model(data, sp, use_text)
        p = clf.predict_proba(inputs.x[sp.test])
        out[name] = {
            **reader_metrics(p.argmax(axis=1), y, data.n_classes),
            "ece": expected_calibration_error(p, y),
            "c": clf.penalty_c or np.nan, "temperature": clf.scaler.temperature_,
            "n_inputs": inputs.x.shape[1],
        }
    return out


def flag_top(risk: np.ndarray, count: int) -> np.ndarray:
    """Flag the ``count`` patients with the highest risk; ties go to the lower row."""
    flags = np.zeros(risk.size, dtype=bool)
    flags[np.argsort(-risk, kind="stable")[:count]] = True
    return flags


def patient_trial(trial: int) -> dict[str, np.ndarray]:
    """Outcome of every test patient under the model, routing and second-reader rules."""
    t = prepare_trial(KEY, trial)
    assert t.data.nurse is not None
    high = t.data.high_acuity
    nurse = t.data.nurse[t.splits.test]
    lac = MondrianConformalPredictor(ALPHA).calibrate(t.p_cal, t.y_cal).predict(t.p_test)
    # Same randomization stream as Mondrian APS at this level in experiment 5.
    rng = method_rng(KEY, trial, 200 + exp5.ALPHAS.index(ALPHA))
    aps = MondrianConformalPredictor(ALPHA, APS, rng).calibrate(t.p_cal, t.y_cal).predict(
        t.p_test)
    tau = tune_softmax_threshold(t.p_cal, t.y_cal, high, ALPHA)
    argmax = t.p_test.argmax(axis=1)
    out: dict[str, np.ndarray] = {
        "row": t.splits.test,
        "model_correct": (argmax == t.y_test).astype(float),
        "model_high": (argmax == HIGH).astype(float),
        "lac_high": lac[:, HIGH].astype(float),
        "auto_mondrian_aps": (route_sets(aps, high) == Route.AUTO).astype(float),
        "auto_softmax_tuned": (route_softmax(t.p_test, tau, high) == Route.AUTO).astype(float),
    }
    eligible = np.flatnonzero(nurse != HIGH)
    risk = t.p_test[eligible, HIGH]
    flags = {"mondrian_lac": lac[eligible, HIGH], "mondrian_aps": aps[eligible, HIGH]}
    n_lac, n_aps = (int(flags[k].sum()) for k in ("mondrian_lac", "mondrian_aps"))
    flags |= {
        "top_risk": flag_top(risk, n_lac), "top_risk_aps_count": flag_top(risk, n_aps),
        # Expected flag rate of a uniformly random choice of the same number of patients.
        "random": np.full(eligible.size, n_lac / eligible.size),
        "random_aps_count": np.full(eligible.size, n_aps / eligible.size),
    }
    for rule, f in flags.items():
        column = np.full(t.y_test.size, np.nan)
        column[eligible] = f
        out[f"flag_{rule}"] = column
    return out


def patient_rates(trials: list[dict[str, np.ndarray]], n: int) -> dict[str, np.ndarray]:
    """Average each outcome per patient over the splits that test the patient."""
    row = np.concatenate([t["row"] for t in trials])
    count = np.bincount(row, minlength=n)
    if (count == 0).any():
        raise RuntimeError("a patient was never in a test part")
    rates = {}
    for key in trials[0]:
        if key != "row":
            values = np.concatenate([t[key] for t in trials])
            rates[key] = np.bincount(row, weights=values, minlength=n) / count
    return rates


def bootstrap_weights(n: int, stream: int) -> np.ndarray:
    """How often each of ``n`` patients is drawn in each of the bootstrap resamples."""
    return child_rng(STREAM_BOOTSTRAP, stream).multinomial(n, np.full(n, 1 / n), N_BOOTSTRAP)


def group_mean(values: np.ndarray, group: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Bootstrap distribution of the mean of ``values`` within ``group``."""
    w = weights[:, group]
    return np.asarray(w @ values[group] / w.sum(axis=1))


def interval(estimate: float, draws: np.ndarray) -> dict[str, float]:
    """Point estimate with a 95% percentile interval."""
    low, up = np.quantile(draws, [0.025, 0.975])
    return {"estimate": float(estimate), "low": float(low), "high": float(up)}


def compare(a: np.ndarray, b: np.ndarray, group: np.ndarray,
            weights: np.ndarray) -> dict[str, Any]:
    """Group means of two patient-level outcomes and their paired difference a - b."""
    da, db = group_mean(a, group, weights), group_mean(b, group, weights)
    ma, mb = float(a[group].mean()), float(b[group].mean())
    diff = interval(ma - mb, da - db)
    return {"first": interval(ma, da), "second": interval(mb, db), "difference": diff,
            "difference_excludes_zero": bool(diff["low"] > 0 or diff["high"] < 0)}


def nurse_and_routing() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Patient-level intervals for sections 7C and 7E and primary comparison 1."""
    data, _ = trial_dataset(KEY, 0)
    assert data.nurse is not None
    n, y, nurse = data.y.size, data.y, data.nurse
    rates = patient_rates(parallel(patient_trial, [(t,) for t in range(N_TRIALS)]), n)
    everyone, high = np.ones(n, dtype=bool), y == HIGH
    w = bootstrap_weights(n, 0)
    model_vs_nurse = {
        "accuracy": compare(rates["model_correct"], (nurse == y).astype(float), everyone, w),
        "missed_high": compare(1 - rates["model_high"], (nurse != HIGH).astype(float), high, w),
    }
    routing = {
        "auto_rate": compare(rates["auto_mondrian_aps"], rates["auto_softmax_tuned"],
                             everyone, w),
        "miss_rate": compare(rates["auto_mondrian_aps"], rates["auto_softmax_tuned"], high, w),
    }
    control = compare(1 - rates["model_high"], 1 - rates["lac_high"], high, w)

    eligible = nurse != HIGH
    missed, others = eligible & high, eligible & ~high
    reader: dict[str, Any] = {
        "n_eligible": eligible.sum(), "n_nurse_misses": missed.sum(), "n_others": others.sum(),
        "rules": {}, "differences": {},
    }
    groups = {"caught": missed, "others_flagged": others}
    draws = {(r, g): group_mean(rates[f"flag_{r}"], m, w)
             for r in RULES for g, m in groups.items()}
    point = {(r, g): float(rates[f"flag_{r}"][m].mean()) for r in RULES
             for g, m in groups.items()}
    for r in RULES:
        reader["rules"][r] = {g: interval(point[r, g], draws[r, g]) for g in groups}
    for a, b in (("mondrian_lac", "top_risk"), ("mondrian_lac", "random"),
                 ("mondrian_aps", "top_risk_aps_count"), ("mondrian_aps", "random_aps_count")):
        entry: dict[str, Any] = {}
        for g in groups:
            d = interval(point[a, g] - point[b, g], draws[a, g] - draws[b, g])
            entry[g] = {**d, "excludes_zero": bool(d["low"] > 0 or d["high"] < 0)}
        reader["differences"][f"{a}_minus_{b}"] = entry
    return {"model_vs_nurse": model_vs_nurse, "second_reader": reader}, routing, control


def worked_example() -> dict[str, Any]:
    """The patient fixed by docs/PROTOCOL.md, section 11, item 5."""
    t = prepare_trial(KEY, 0)
    assert t.data.text is not None and t.data.nurse is not None
    candidates = np.flatnonzero((t.y_test == HIGH) & (t.p_test.argmax(axis=1) != HIGH))
    i = candidates[np.argmin(t.splits.test[candidates])]
    row = int(t.splits.test[i])
    cp = MondrianConformalPredictor(ALPHA).calibrate(t.p_cal, t.y_cal)
    member = cp.predict(t.p_test[i:i + 1])[0]
    names = t.data.class_names
    return {
        "rule": "split 0, lowest-numbered high-acuity test patient missed by argmax",
        "row_in_file": row + 1, "chief_complaint": t.data.text[row],
        "expert_level": names[t.data.y[row]], "nurse_level": names[t.data.nurse[row]],
        "probabilities": dict(zip(names, t.p_test[i], strict=True)),
        "minimum_probability_to_enter": dict(zip(names, 1 - cp.thresholds_, strict=True)),
        "most_probable": names[int(t.p_test[i].argmax())],
        "prediction_set": [c for c, m in zip(names, member, strict=True) if m],
    }


def coverage(key: str) -> dict[str, Any]:
    """Section 7B: experiment 2's methods on one label grouping."""
    trials = parallel(exp2.one_trial, [(key, t) for t in range(N_TRIALS)])
    data, _ = trial_dataset(key, 0)
    methods = {m: summarize_records([t[m] for t in trials]) for m in exp2.METHODS}
    for name in ("mondrian", "mondrian_clinical"):
        flags = np.array([t[name]["saturated"] for t in trials])
        methods[name]["any_infinite_threshold"] = float(flags.any(axis=1).mean())
    return {
        "title": SPECS[key].title, "class_names": data.class_names,
        "class_sizes": np.bincount(data.y, minlength=data.n_classes),
        "class_frequencies": np.bincount(data.y, minlength=data.n_classes) / data.y.size,
        "alpha_clinical": SPECS[key].alpha_clinical,
        "min_calibration_size": [min_calibration_size(ALPHA)] * data.n_classes,
        "calibration_counts": exp2.calibration_counts(trials, data.class_names),
        "methods": methods,
    }


def run() -> dict[str, Any]:
    data, sp = trial_dataset(KEY, 0)
    assert data.hospital is not None and data.nurse is not None and data.text is not None
    site = {str(h): {
        "rows": int((data.hospital == h).sum()),
        "high_share": float((data.y[data.hospital == h] == HIGH).mean()),
    } for h in (1, 2)}
    trials = parallel(base_trial, [(t,) for t in range(N_TRIALS)])
    nurse, routing, control = nurse_and_routing()
    common = {"trials": N_TRIALS, "alpha": ALPHA}
    save_results("ktas_models", {**common, "c_grid": C_GRID, "bootstrap": N_BOOTSTRAP}, {
        "dataset": {
            "rows": data.y.size, "features": data.x.shape[1], "hospitals": site,
            "class_sizes": np.bincount(data.y), "class_names": data.class_names,
            "split_sizes": [idx.size for idx in sp.as_dict().values()],
        },
        "models": {m: summarize_records([t[m] for t in trials]) for m in trials[0]},
        "missed_by_argmax_vs_mondrian": control,
    })
    levels = save_results("ktas_coverage", common, {key: coverage(key) for key in KTAS_LEVELS})
    exp2.plot(levels, "ktas_fig1_coverage")
    exp3.run([KEY], "ktas_risk_control", "ktas_fig3_risk_control")
    exp5.run([KEY], "ktas_routing", "ktas_fig4_routing")
    save_results("ktas_routing_patients", {**common, "bootstrap": N_BOOTSTRAP,
                                           "level": ALPHA}, routing)
    save_results("ktas_nurse", {**common, "bootstrap": N_BOOTSTRAP}, nurse)
    return save_results("ktas_example", common, worked_example())


if __name__ == "__main__":
    run()
