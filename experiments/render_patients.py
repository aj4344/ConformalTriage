"""README sections, SUMMARY.md text and LaTeX tables for the emergency-patient study.

Called by ``render.py``. Every number is read from ``results/ktas_*.json``.
"""

from __future__ import annotations

from typing import Any

KTAS_FILES = ("ktas_models", "ktas_coverage", "ktas_risk_control", "ktas_routing",
              "ktas_routing_patients", "ktas_transfer", "ktas_nurse", "ktas_example")
METHODS_B = {
    "argmax": "Most probable class only", "lac": "Marginal LAC", "aps": "Marginal APS",
    "raps": "Marginal RAPS", "mondrian": "Mondrian LAC",
    "mondrian_clinical": "Mondrian LAC, stricter for urgent classes",
}
METHODS_C = {
    "softmax_tuned": "Softmax threshold, tuned on calibration data",
    "softmax_hindsight": "Softmax Threshold (hindsight oracle, non-deployable)",
    "marginal_aps": "Marginal APS", "mondrian_aps": "Mondrian APS",
    "crc": "Conformal risk control",
}
METHODS_D = {
    "argmax": "Most probable class only", "lac": "Marginal LAC", "mondrian": "Mondrian LAC",
    "weighted": "Weighted marginal LAC", "weighted_capped": "Weighted marginal LAC, capped",
    "weighted_mondrian": "Weighted Mondrian LAC",
    "weighted_mondrian_capped": "Weighted Mondrian LAC, capped",
}
RULES_E = {
    "mondrian_lac": "Mondrian LAC set contains high", "top_risk": "Same number, highest risk",
    "random": "Same number, at random", "mondrian_aps": "Mondrian APS set contains high",
    "top_risk_aps_count": "Same number, highest risk",
    "random_aps_count": "Same number, at random",
}
READERS = {"structured": "Model, measurements only",
           "structured_text": "Model, measurements and chief complaint",
           "nurse": "Triage nurse"}
Stat = dict[str, float]


def build_patients(raw: dict[str, Any]) -> dict[str, Any]:
    """The ``patients`` branch of ``summary.json``; every entry is copied from a result file."""
    res = {name: raw[name]["results"] for name in KTAS_FILES}
    routing = res["ktas_routing"]["ktas3"]["methods"]
    cfg = raw["ktas_routing"]["metadata"]["config"]
    risk = res["ktas_risk_control"]["ktas3"]
    return {
        "settings": {name: raw[name]["metadata"]["config"] for name in KTAS_FILES},
        **res["ktas_models"],
        "coverage": res["ktas_coverage"],
        "risk_control": {
            "n_levels": len(risk["alpha_risk"]),
            "n_above_target": risk["methods"]["crc"]["n_above_target"],
            "n_above_target_reshuffled": risk["methods"]["crc"]["n_above_target_reshuffled"],
            "by_target": {f"{a:g}": {"risk": r, "size": s} for a, r, s in zip(
                risk["alpha_risk"], risk["methods"]["crc"]["risk"],
                risk["methods"]["crc"]["size"], strict=True)},
        },
        "routing": {m: {
            f"{lvl:g}": {k: routing[m][k][i] for k in ("auto_rate", "miss_rate", "miss_ucb")}
            for i, lvl in enumerate(cfg["taus"] if m == "softmax_hindsight" else cfg["alphas"])
        } for m in METHODS_C},
        "routing_levels": len(cfg["alphas"]),
        "softmax_levels_exceeded": sum(
            r["mean"] > a for r, a in zip(routing["softmax_tuned"]["miss_rate"], cfg["alphas"],
                                          strict=True)),
        "routing_patients": res["ktas_routing_patients"],
        "transfer": {d: {**v, "drop": _drop(v["high_coverage_patients"]["difference"])}
                     for d, v in res["ktas_transfer"].items()},
        "nurse_comparison": res["ktas_nurse"],
        "example": res["ktas_example"],
    }


def _drop(difference: Stat) -> Stat:
    """The loss of coverage as a positive number, with its interval reordered."""
    return {"estimate": -difference["estimate"], "low": -difference["high"],
            "high": -difference["low"]}


def _ms(s: Stat, digits: int = 3) -> str:
    return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}"


def _pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}%"


def _ci(s: Stat) -> str:
    return f"{_pct(s['estimate'])} ({100 * s['low']:.1f} to {100 * s['high']:.1f})"


def _points(s: Stat) -> str:
    return (f"{100 * s['estimate']:.1f} points (95% interval {100 * s['low']:.1f} to "
            f"{100 * s['high']:.1f})")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def reuse_note(p: dict[str, Any]) -> str:
    """The caveat attached to every table of this study."""
    return (f"*Mean ± standard deviation over {p['settings']['ktas_models']['trials']} random "
            f"splits. The splits reuse the same {p['dataset']['rows']:,} patients, so the "
            "spread is not the uncertainty for new patients.*")


def patient_note(p: dict[str, Any]) -> str:
    """Caveat for tables with bootstrap intervals."""
    return (f"*95% intervals from {p['settings']['ktas_nurse']['bootstrap']:,} bootstrap "
            f"resamples of patients. The splits reuse the same {p['dataset']['rows']:,} patients, "
            "so the spread across splits is not the uncertainty for new patients, and it is not "
            "shown here. The intervals do not include the effect of training on other patients.*")


def _findings(p: dict[str, Any]) -> list[str]:
    m, t = p["models"], p["transfer"]
    three = p["coverage"]["ktas3"]["methods"]
    a, b = t["1_to_2"], t["2_to_1"]
    ha, hb = (d["high_coverage_patients"] for d in (a, b))
    na, nb = (str(d["smallest_restoring_size"]) for d in (a, b))
    rule = p["nurse_comparison"]["second_reader"]
    return [
        "**In short**", "",
        f"1. **The model alone is not safe.** It misses "
        f"{_pct(m['structured_text']['missed_high']['mean'])} of high-acuity patients. The triage "
        f"nurse misses {_pct(m['nurse']['missed_high']['mean'])} of the same patients.",
        "2. **Conformal prediction controls the misses, at a price.** Mondrian sets contain "
        f"\"high\" for {_pct(three['mondrian']['class_coverage'][0]['mean'])} of high-acuity "
        f"patients (target {_pct(1 - p['settings']['ktas_coverage']['alpha'], 0)}), but keep "
        f"{three['mondrian']['mean_size']['mean']:.2f} of 3 classes on average. The usual "
        "marginal method reaches the overall target and covers only "
        f"{_pct(three['lac']['class_coverage'][0]['mean'])} of high-acuity patients.",
        "3. **The control does not survive a move to another hospital.** High-acuity coverage "
        f"falls to {_pct(ha['transfer']['estimate'])} from hospital 1 to 2 and to "
        f"{_pct(hb['transfer']['estimate'])} from 2 to 1. Weighting does not repair it. "
        f"Recalibration needs {na} and {nb} labelled patients from the new hospital, and "
        f"then sends {_pct(a['recalibration'][na]['contains_high']['mean'])} and "
        f"{_pct(b['recalibration'][nb]['contains_high']['mean'])} of all patients to the "
        "high-acuity stream.",
        "4. **As a second reader it catches many nurse misses, but conformal prediction does not "
        "rank patients better.** It flags "
        f"{_pct(rule['rules']['mondrian_lac']['caught']['estimate'])} of the "
        f"{rule['n_nurse_misses']} patients the nurse under-rated and "
        f"{_pct(rule['rules']['mondrian_lac']['others_flagged']['estimate'])} of the others. "
        "Flagging the same number by predicted risk gives the same patients.", "",
    ]


def _base(p: dict[str, Any]) -> list[str]:
    rows = [[label, _ms(p["models"][r]["accuracy"]), _ms(p["models"][r]["macro_f1"]),
             _ms(p["models"][r]["ece"]) if "ece" in p["models"][r] else "",
             _ms(p["models"][r]["missed_high"])] for r, label in READERS.items()]
    cmp_ = p["nurse_comparison"]["model_vs_nurse"]
    ctrl = p["missed_by_argmax_vs_mondrian"]
    return [
        "### A. The model and the nurse", "",
        "Both are compared with the expert panel on the same test patients. \"Missed\" means that "
        "a high-acuity patient was placed in a lower class.", "",
        _table(["Reader", "Accuracy", "Macro-F1", "Calibration error", "High-acuity missed"],
               rows), "", reuse_note(p), "",
        "**The nurse is better than the model.** The model's accuracy is lower by "
        f"{_points({k: -v for k, v in _flip(cmp_['accuracy']['difference']).items()})}, and it "
        f"misses more high-acuity patients by {_points(cmp_['missed_high']['difference'])}. "
        "The experts judged from the nurse's records, which may favour the nurse.", "",
        "For new patients, the interval for the model's missed share is "
        f"{_ci(ctrl['first'])}. With Mondrian sets it is {_ci(ctrl['second'])}. Intervals count "
        "every patient once, so their centres can differ slightly from the table.", "",
    ]


def _flip(s: Stat) -> Stat:
    """Reorder an interval so that its negation reads low to high."""
    return {"estimate": s["estimate"], "low": s["high"], "high": s["low"]}


def _coverage(p: dict[str, Any]) -> list[str]:
    three, five = p["coverage"]["ktas3"], p["coverage"]["ktas5"]
    rows = [[label, _ms(three["methods"][m]["coverage"]),
             *[_ms(c) for c in three["methods"][m]["class_coverage"]],
             _ms(three["methods"][m]["mean_size"], 2)] for m, label in METHODS_B.items()]
    names = [f"{n} ({c})" for n, c in zip(three["class_names"], three["class_sizes"],
                                          strict=True)]
    rows5 = [[label, _ms(five["methods"][m]["coverage"]),
              *[f"{c['mean']:.3f}" for c in five["methods"][m]["class_coverage"]],
              f"{five['methods'][m]['mean_size']['mean']:.2f}",
              _pct(five["methods"][m].get("any_infinite_threshold", 0.0))]
             for m, label in METHODS_B.items()]
    names5 = [f"{n} ({c})" for n, c in zip(five["class_names"], five["class_sizes"],
                                           strict=True)]
    count = five["calibration_counts"]["level 1"]
    strict = " / ".join(f"{a:.2f}" for a in three["alpha_clinical"])
    return [
        "### B. Coverage at error rate 0.10", "",
        "Coverage is the share of patients whose set contains the expert's class. The number of "
        "patients in each class is in brackets.", "",
        _table(["Method", "Overall", *names, "Set size"], rows), "", reuse_note(p), "",
        f"The last row uses error rates {strict}. No threshold was infinite.", "",
        "![Coverage by class on emergency patients](figures/ktas_fig1_coverage.png)", "",
        "**Five levels do not work with this many patients.** Level 1 has "
        f"{five['class_sizes'][0]} patients, of whom {count['mean']:.1f} reach calibration on "
        f"average ({count['min']} to {count['max']}). A finite threshold needs "
        f"{five['min_calibration_size'][0]}. In "
        f"{_pct(five['methods']['mondrian']['any_infinite_threshold'])} of splits Mondrian "
        "therefore puts level 1 in every set.", "",
        _table(["Method", "Overall", *names5, "Set size", "Splits with an infinite threshold"],
               rows5), "", reuse_note(p), "",
    ]


def _routing(p: dict[str, Any]) -> list[str]:
    rc, routing, pat = p["risk_control"], p["routing"], p["routing_patients"]
    targets = ("0.02", "0.05", "0.1")
    rows = [[f"{float(a):.2f}", f"{rc['by_target'][a]['risk']['mean']:.4f} ± "
             f"{rc['by_target'][a]['risk']['se']:.4f}",
             f"{rc['by_target'][a]['size']['mean']:.2f}"] for a in targets]
    rows2 = []
    for m, label in METHODS_C.items():
        hindsight = m == "softmax_hindsight"
        for lvl in ("0.95", "0.8") if hindsight else targets:
            r = routing[m][lvl]
            rows2.append([f"{label}, {'τ' if hindsight else 'level'} = {float(lvl):.2f}",
                          _ms(r["auto_rate"]), _ms(r["miss_rate"]),
                          f"{r['miss_ucb']['mean']:.3f}"])
    soft, mon = routing["softmax_tuned"], routing["mondrian_aps"]
    auto, miss = pat["auto_rate"], pat["miss_rate"]
    return [
        "### C. Risk control and routing", "",
        "Test under-triage risk of conformal risk control, mean ± standard error over the "
        "splits:", "",
        _table(["Target risk", "Risk", "Set size"], rows), "",
        reuse_note(p).replace("standard deviation", "standard error"), "",
        f"The mean is above the target at {rc['n_above_target']} of {rc['n_levels']} levels, and "
        f"at {rc['n_above_target_reshuffled']} after "
        f"{p['settings']['ktas_risk_control']['reshuffles_per_trial']} redraws per split. The "
        "average is controlled, but high-acuity patients are not protected: at target 0.10 this "
        f"policy handles {_pct(routing['crc']['0.1']['miss_rate']['mean'])} of them "
        "automatically.", "",
        "Routing: a case is handled automatically if its set holds one class and that class is "
        "not high. Miss rate = share of high-acuity patients handled automatically. UCB = "
        "one-sided 95% Clopper-Pearson bound per split, averaged.", "",
        _table(["Policy", "Handled automatically", "Miss rate", "Miss UCB"], rows2), "",
        reuse_note(p), "",
        "![Routing on emergency patients](figures/ktas_fig4_routing.png)", "",
        "**Neither policy wins outright at level 0.10.** The tuned softmax threshold handles "
        f"{_ci(auto['second'])} of cases against {_ci(auto['first'])} for Mondrian APS, and "
        f"misses {_ci(miss['second'])} of high-acuity patients against {_ci(miss['first'])}. "
        "Both differences exclude zero. At a similar miss rate the two are close: softmax at "
        f"level 0.05 handles {_pct(soft['0.05']['auto_rate']['mean'])} and misses "
        f"{_pct(soft['0.05']['miss_rate']['mean'])}; Mondrian APS at 0.10 handles "
        f"{_pct(mon['0.1']['auto_rate']['mean'])} and misses "
        f"{_pct(mon['0.1']['miss_rate']['mean'])}. The softmax rule has no guarantee: its mean "
        f"miss rate is slightly above its level at {p['softmax_levels_exceeded']} of "
        f"{p['routing_levels']} levels.", "",
    ]


def _transfer(p: dict[str, Any]) -> list[str]:
    t, cfg = p["transfer"], p["settings"]["ktas_transfer"]
    a, b = t["1_to_2"], t["2_to_1"]
    ha, hb = a["high_coverage_patients"], b["high_coverage_patients"]

    def cells(d: dict[str, Any], place: str, m: str) -> list[str]:
        r = d[place][m]
        return [_ms(r["class_coverage"][0]), f"{r['mean_size']['mean']:.2f}",
                _pct(r["infinite_rate"]["mean"]) if "infinite_rate" in r else ""]

    rows = [[f"Home: {METHODS_D[m]}", *cells(a, "home", m), *cells(b, "home", m)]
            for m in ("argmax", "lac", "mondrian")]
    rows += [[f"New hospital: {label}", *cells(a, "transfer", m), *cells(b, "transfer", m)]
             for m, label in METHODS_D.items()]
    recal = []
    for d in (a, b):
        for n, r in d["recalibration"].items():
            recal.append([
                f"{d['source']} to {d['target']}, {n} patients",
                f"{r['n_high_in_sample']['mean']:.1f}", _ms(r["class_coverage"][0]),
                _pct(r["finite"]["mean"]), _pct(r["low_coverage"]["mean"]),
                f"{r['mean_size']['mean']:.2f}", _pct(r["contains_high"]["mean"]),
                "yes" if r["restores"] else "no"])
    wa, wb = (d["transfer"]["weighted_mondrian"] for d in (a, b))
    ca, cb = (d["transfer"]["weighted_mondrian_capped"] for d in (a, b))
    na, nb = (str(d["smallest_restoring_size"]) for d in (a, b))
    return [
        "### D. Moving to another hospital", "",
        f"The model and its thresholds come from one hospital only. Hospital 1 is a local "
        f"department ({a['n_source']} patients, "
        f"{_pct(p['dataset']['hospitals']['1']['high_share'])} high-acuity), hospital 2 a "
        f"regional one ({b['n_source']}, {_pct(p['dataset']['hospitals']['2']['high_share'])}). "
        "\"Home\" tests on held-out patients of the same hospital, \"new hospital\" on every "
        "patient of the other one.", "",
        "![Moving to another hospital](figures/ktas_fig2_transfer.png)", "",
        _table(["Method", "1 to 2: high-acuity coverage", "Set size", "Infinite thresholds",
                "2 to 1: high-acuity coverage", "Set size", "Infinite thresholds"], rows), "",
        reuse_note(p), "",
        "**Mondrian coverage drops in both directions.** From hospital 1 to 2 it goes from "
        f"{_ci(ha['home'])} to {_ci(ha['transfer'])}, and from 2 to 1 from {_ci(hb['home'])} to "
        f"{_ci(hb['transfer'])} (95% intervals over patients). Both drops exclude zero.", "",
        "**Weighting does not repair it.** The estimated weights put almost everything on a few "
        "calibration patients: the high class is left with an effective "
        f"{wa['ess_high']['mean']:.1f} and {wb['ess_high']['mean']:.1f} patients, when a finite "
        "threshold needs "
        f"{p['coverage']['ktas3']['min_calibration_size'][0]} even without weights. Part of this "
        "may come from the weight model, which has many text columns and few patients. From 1 "
        f"to 2 coverage is {wa['class_coverage'][0]['mean']:.3f}, lower than without weights. "
        "Where weighted coverage is above the target, the threshold is infinite for "
        f"{_pct(ca['infinite_rate']['mean'])} to {_pct(cb['infinite_rate']['mean'])} of "
        "patients: their sets contain high because the method gave up. This study cannot tell "
        "how much of the loss comes from a different patient mix and how much from a different "
        "relation between symptoms and urgency. [THEORY.md](THEORY.md) explains why weighting "
        "could only fix the first.", "",
        "**Recalibration works, but the result is not very useful.** Only the thresholds are "
        "recomputed, on labelled patients of the new hospital. \"Restored\" was defined in "
        f"advance: mean coverage of at least {cfg['min_coverage']:.2f} and a finite threshold in "
        f"at least {_pct(cfg['min_finite'], 0)} of splits.", "",
        _table(["Direction and sample", "High-acuity in sample", "High-acuity coverage",
                "Finite threshold", f"Splits under {cfg['low_coverage']:.2f}", "Set size",
                "All patients flagged high", "Restored"], recal), "", reuse_note(p), "",
        f"The smallest size that restores coverage is {na} from 1 to 2 and {nb} from 2 to 1. The "
        f"first result is borderline: exactly "
        f"{_pct(a['recalibration'][na]['finite']['mean'], 0)} of its thresholds are finite. "
        f"From 2 to 1, 100 patients just miss ({_pct(b['recalibration']['100']['finite']['mean'])} "
        "finite). Read these as rough sizes: other random splits could move either by one step. "
        "Coverage near 100% at the smallest sizes means that every set contains high. Large sets "
        "are not only a transfer problem: at home, "
        f"{_pct(a['home']['mondrian']['contains_high']['mean'])} (hospital 1) and "
        f"{_pct(b['home']['mondrian']['contains_high']['mean'])} (hospital 2) of patients are "
        "already flagged high, because the model separates the classes poorly.", "",
    ]


def _second_reader(p: dict[str, Any]) -> list[str]:
    s = p["nurse_comparison"]["second_reader"]
    rows = [[label, _ci(s["rules"][r]["caught"]), _ci(s["rules"][r]["others_flagged"])]
            for r, label in RULES_E.items()]
    aps = s["differences"]["mondrian_aps_minus_top_risk_aps_count"]["caught"]
    rnd = s["differences"]["mondrian_lac_minus_random"]["caught"]
    return [
        "### E. Second reader for the nurse", "",
        f"The nurse rated {s['n_eligible']:,} patients as level 3 to 5. The experts put "
        f"{s['n_nurse_misses']} of them in the high class. A second reader flags patients for "
        "another look.", "",
        _table(["Rule", f"Nurse misses caught (of {s['n_nurse_misses']})",
                f"Others flagged (of {s['n_others']:,})"], rows), "", patient_note(p), "",
        "- **Better than chance:** the Mondrian LAC rule catches more nurse misses than random "
        f"flagging, by {_points(rnd)}.",
        "- **Not better than sorting by risk:** the LAC rule is a cut-off on the predicted "
        "probability of high, so it flags the same patients. What calibration adds is the choice "
        "of how many to flag. The APS rule differs from sorting by risk by "
        f"{_points(aps)}, which does not show a winner.",
        f"- **The cost is high:** close to half of the other {s['n_others']:,} patients are "
        "flagged too. The 90% guarantee is for all high-acuity patients, not for those the nurse "
        "missed.", "",
    ]


def patients_section(p: dict[str, Any]) -> str:
    """The generated README section on emergency patients."""
    parts = (_findings, _base, _coverage, _routing, _transfer, _second_reader)
    return "\n".join(line for make in parts for line in make(p)).strip()


def patient_limitations(p: dict[str, Any]) -> list[str]:
    """Limitations of the emergency-patient study, with their numbers."""
    m = p["models"]
    routing = p["routing"]
    return [
        f"- **One small retrospective study.** {p['dataset']['rows']:,} patients from two "
        "hospitals in one country. Repeated splits do not make it larger.",
        "- **Labels are opinions, not outcomes.** The expert panel judged urgency from the "
        "nurse's records. Whether a patient got worse is not known.",
        "- **The nurse is better than the model:** accuracy "
        f"{m['nurse']['accuracy']['mean']:.3f} against "
        f"{m['structured_text']['accuracy']['mean']:.3f}, and "
        f"{_pct(m['nurse']['missed_high']['mean'])} against "
        f"{_pct(m['structured_text']['missed_high']['mean'])} of high-acuity patients missed.",
        "- **Simpler methods match conformal prediction in places.** Sorting by predicted risk "
        "is as good as the conformal second reader. A tuned softmax threshold handles more "
        "emergency cases automatically at level 0.10 "
        f"({_pct(routing['softmax_tuned']['0.1']['auto_rate']['mean'])} against "
        f"{_pct(routing['mondrian_aps']['0.1']['auto_rate']['mean'])}), at a higher miss rate, "
        "and it gives a better trade-off on the fetal records.",
        "- **Not a blind study.** An exploratory run came before [PROTOCOL.md](PROTOCOL.md), "
        "which says so.",
    ]


def summary_text(p: dict[str, Any], s: dict[str, Any]) -> str:
    """The generated body of SUMMARY.md."""
    m, t, ex = p["models"], p["transfer"], p["example"]
    three = p["coverage"]["ktas3"]["methods"]
    a, b = t["1_to_2"], t["2_to_1"]
    na, nb = (str(d["smallest_restoring_size"]) for d in (a, b))

    def high(d: dict[str, Any], place: str) -> str:
        return _pct(d[place]["mondrian"]["class_coverage"][0]["mean"])

    sec = p["nurse_comparison"]["second_reader"]
    ctg = s["class_conditional"]["ctg"]["dataset"]
    prob, need = ex["probabilities"], ex["minimum_probability_to_enter"]
    row = " | ".join
    inside = set(ex["prediction_set"])
    lines = [
        "## The data", "",
        f"- **Emergency patients (main evidence):** {p['dataset']['rows']:,} real visits to two "
        "Korean emergency departments. Experts rated how urgent each patient was. Three classes "
        f"are used: high ({p['dataset']['class_sizes'][0]} patients), urgent "
        f"({p['dataset']['class_sizes'][1]}) and lower ({p['dataset']['class_sizes'][2]}).",
        f"- **Fetal monitoring:** {ctg['rows']:,} public heart-rate records, a second real "
        "dataset.",
        "- **Simulated data:** used only to check the theorems, because there the truth is "
        "known.", "",
        "## Three main findings", "",
        f"1. **The model alone misses too many urgent patients.** It misses "
        f"{_pct(m['structured_text']['missed_high']['mean'])} of high-acuity patients. The triage "
        f"nurse misses {_pct(m['nurse']['missed_high']['mean'])}.",
        "2. **Conformal prediction controls this inside the same population.** Calibrated class by "
        f"class, the set contains \"high\" for "
        f"{_pct(three['mondrian']['class_coverage'][0]['mean'])} of high-acuity patients. The "
        f"usual version covers only {_pct(three['lac']['class_coverage'][0]['mean'])} of them, "
        f"although it is right for {_pct(three['lac']['coverage']['mean'])} of patients overall. "
        f"The price is a longer list: {three['mondrian']['mean_size']['mean']:.2f} of 3 classes "
        "on average.",
        "3. **The control breaks at a different hospital.** Coverage of high-acuity patients "
        f"falls from {high(a, 'home')} to {high(a, 'transfer')} in one direction and from "
        f"{high(b, 'home')} to {high(b, 'transfer')} in the other. Weighting did not fix it. New "
        f"thresholds from {na} or {nb} labelled local patients did, but then "
        f"{_pct(a['recalibration'][na]['contains_high']['mean'])} and "
        f"{_pct(b['recalibration'][nb]['contains_high']['mean'])} of all patients are flagged as "
        "possibly high.", "",
        f"These are averages over {p['settings']['ktas_models']['trials']} random splits of the "
        "same patients. The spread across splits is not the uncertainty for new patients; the "
        "[README](README.md) gives intervals.", "",
        "## What it cannot claim", "",
        "- It is not a new method. It is a careful application and test of known ones.",
        "- It is not validated for clinical use. The study is small, looks back at old records, "
        "and covers two hospitals.",
        "- The labels are expert opinions made from the nurse's records, not what happened to the "
        "patients.",
        "- It does not beat the nurse. As a second reader it finds "
        f"{_pct(sec['rules']['mondrian_lac']['caught']['estimate'])} of the "
        f"{sec['n_nurse_misses']} patients the nurse under-rated, but flags "
        f"{_pct(sec['rules']['mondrian_lac']['others_flagged']['estimate'])} of the others, and "
        "simply sorting by predicted risk does equally well.",
        "- The 90% promise is an average over a group. It says nothing certain about one patient.",
        "", "## One worked example", "",
        "This patient was chosen by a rule fixed before any result was seen: the first "
        "high-acuity test patient in the first split whose most probable class is not high.", "",
        f"Chief complaint: \"{ex['chief_complaint']}\". Experts: **{ex['expert_level'].lower()}**. "
        f"Nurse: {ex['nurse_level'].lower()}.", "",
        "| " + row(["Class", "Model probability", "Needed to enter the set", "In the set"]) + " |",
        "|---|---:|---:|---|",
        *["| " + row([c, f"{prob[c]:.3f}", f"{need[c]:.3f}", "yes" if c in inside else "no"])
          + " |" for c in prob], "",
        "The prediction set is {" + ", ".join(ex["prediction_set"]) + "}. "
        + ("It contains the experts' class, so the patient would be flagged although the model's "
           "first choice was wrong."
           if ex["expert_level"] in inside else
           "**It misses the experts' class.** The probability of high is below the cut-off, so "
           "the set is confident and wrong. This is one of the roughly one in ten high-acuity "
           "patients that a 90% target allows to be missed. A larger set would have been a "
           "warning; this one gives none."),
    ]
    return "\n".join(lines)


def _tex_ms(s: Stat, digits: int = 3) -> str:
    return f"{s['mean']:.{digits}f}\\,{{\\scriptsize$\\pm$\\,{s['std']:.{digits}f}}}"


def tex_tables(p: dict[str, Any]) -> dict[str, list[str]]:
    """Table bodies for the report."""
    three = p["coverage"]["ktas3"]["methods"]
    coverage = [
        f"{label} & " + " & ".join([
            _tex_ms(three[m]["coverage"]), *[_tex_ms(c) for c in three[m]["class_coverage"]],
            _tex_ms(three[m]["mean_size"], 2)]) + r" \\"
        for m, label in METHODS_B.items()]
    a, b = p["transfer"]["1_to_2"], p["transfer"]["2_to_1"]

    def cells(d: dict[str, Any], place: str, m: str) -> list[str]:
        r = d[place][m]
        inf = f"{100 * r['infinite_rate']['mean']:.1f}" if "infinite_rate" in r else "--"
        return [_tex_ms(r["class_coverage"][0]), f"{r['mean_size']['mean']:.2f}", inf]

    move = [r"\multicolumn{7}{l}{\emph{Home}} \\"]
    move += [f"{METHODS_D[m]} & " + " & ".join(cells(a, "home", m) + cells(b, "home", m))
             + r" \\" for m in ("argmax", "lac", "mondrian")]
    move += [r"\midrule \multicolumn{7}{l}{\emph{New hospital, no labels}} \\"]
    move += [f"{label} & " + " & ".join(cells(a, "transfer", m) + cells(b, "transfer", m))
             + r" \\" for m, label in METHODS_D.items()]
    move += [r"\midrule \multicolumn{7}{l}{\emph{New hospital, Mondrian LAC recalibrated on $n$ "
             r"labelled patients}} \\"]
    for n in a["recalibration"]:
        row = []
        for d in (a, b):
            r = d["recalibration"][n]
            row += [_tex_ms(r["class_coverage"][0]), f"{r['mean_size']['mean']:.2f}",
                    f"{100 * (1 - r['finite']['mean']):.1f}"]
        move.append(f"$n = {n}$ & " + " & ".join(row) + r" \\")
    return {"tablePatientCoverage": coverage, "tableTransfer": move}
