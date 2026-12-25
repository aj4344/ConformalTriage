"""Summary branch and LaTeX tables for the emergency-patient study.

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
