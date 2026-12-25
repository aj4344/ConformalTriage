"""Check that the numbers in README.md and report/report.tex come from ``results/``.

Usage: python experiments/audit.py [--rerun]

1. ``summary.json``, the README results table and ``report/results.tex`` equal what ``render.py``
   builds from the experiment files now on disk.
2. Every other numeral in the two documents is listed below, with the key that stores its value
   or with the reason why it is not a result. An unlisted numeral is an error.
3. Every key the report reads exists.

``--rerun`` also repeats all experiments and requires every output file to be byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, ROOT  # noqa: E402
from render import (  # noqa: E402
    _load,
    build_summary,
    find_readme_table,
    flatten,
    readme_table,
    tex_block,
)

NUMERAL = re.compile(r"(?<![\w.\\])\d+(?:,\d{3})*(?:\.\d+)?")
CTG, DGP = "class_conditional.ctg", "class_conditional.dgp"

# Numeral -> result key, or "1 - key". The stored value must round to the numeral.
PATIENTS, THREE = "patients", "patients.coverage.ktas3.methods"
MOVE_12, MOVE_21 = "patients.transfer.1_to_2", "patients.transfer.2_to_1"
READER = "patients.nurse_comparison.second_reader"
ROUTES = "patients.routing_patients"
README_KEYS = {
    "1,267": f"{PATIENTS}.dataset.rows",
    "246": f"{PATIENTS}.dataset.class_sizes.0",
    "200": "settings.exp2.trials",
    "0.10": "settings.exp2.alpha",
    "90": "1 - settings.exp2.alpha",
    "42": "settings.master_seed",
    # finding 1
    "46.1": f"{PATIENTS}.models.structured_text.missed_high.mean",
    "13.4": f"{PATIENTS}.models.nurse.missed_high.mean",
    "68.4": f"{PATIENTS}.models.structured_text.accuracy.mean",
    "88.7": f"{PATIENTS}.models.nurse.accuracy.mean",
    # finding 2
    "77.2": f"{THREE}.lac.class_coverage.0.mean",
    "90.1": f"{THREE}.mondrian.class_coverage.0.mean",
    "1.86": f"{THREE}.mondrian.mean_size.mean",
    # finding 3
    "91.8": f"{MOVE_12}.home.mondrian.class_coverage.0.mean",
    "80.7": f"{MOVE_12}.transfer.mondrian.class_coverage.0.mean",
    "90.2": f"{MOVE_21}.home.mondrian.class_coverage.0.mean",
    "69.2": f"{MOVE_21}.transfer.mondrian.class_coverage.0.mean",
    "71.8": f"{MOVE_12}.transfer.weighted_mondrian.class_coverage.0.mean",
    "78.3": f"{MOVE_21}.transfer.weighted_mondrian.infinite_rate.mean",
    "50": f"{MOVE_12}.smallest_restoring_size",
    "88.3": f"{MOVE_12}.recalibration.50.contains_high.mean",
    "87.9": f"{MOVE_21}.recalibration.200.contains_high.mean",
    # finding 4
    "34": f"{READER}.n_nurse_misses",
    "80.3": f"{READER}.rules.mondrian_lac.caught.estimate",
    "45.6": f"{READER}.rules.mondrian_lac.others_flagged.estimate",
    # limitations
    "32.1": f"{ROUTES}.auto_rate.second.estimate",
    "21.0": f"{ROUTES}.auto_rate.first.estimate",
    "10.5": f"{ROUTES}.miss_rate.second.estimate",
    "4.6": f"{ROUTES}.miss_rate.first.estimate",
    "80.5": "escalation.ctg.methods.softmax_tuned.0.05.auto_rate.mean",
    "71.5": "escalation.ctg.methods.mondrian_aps.0.1.auto_rate.mean",
    "5.2": "escalation.ctg.methods.mondrian_aps.0.1.miss_rate.mean",
    "23.2": f"{PATIENTS}.routing.crc.0.1.miss_rate.mean",
    "2,126": f"{CTG}.dataset.rows",
    "352": f"{CTG}.dataset.recordings",
    "48": f"{CTG}.dataset.acquisition_dates",
    "0.933": f"{CTG}.methods.argmax.coverage.mean",
    "0.873": f"{CTG}.date_grouped.accuracy.mean",
    "0.888": f"{CTG}.date_grouped.mondrian_pathologic_coverage.mean",
    "0.121": f"{CTG}.date_grouped.mondrian_pathologic_coverage.std",
    "0.02": f"{CTG}.alpha_clinical.0",
    "49": f"{CTG}.min_calibration_size.0",
    "61.1": f"{CTG}.calibration_counts.pathologic.mean",
}
REPORT_KEYS = {
    "0.10": "settings.exp2.alpha",
    "0.90": "1 - settings.exp2.alpha",
    "90": "1 - settings.exp2.alpha",
    "95": "1 - settings.exp5.delta",
    "98": f"1 - {DGP}.alpha_clinical.0",
    "0.02": f"{CTG}.alpha_clinical.0",
    "0.05": f"{CTG}.alpha_clinical.1",
    "0.1": "settings.exp3.eta",
    "0.01": "settings.exp5.alphas.0",
    "0.20": "settings.exp5.alphas.5",
    "200": "settings.exp2.trials",
    "50": "settings.exp2.ablation_trials",
    "25": "settings.exp3.reshuffles_per_trial",
    "100": "coverage_law.rows.0.n_cal",
    "300": "coverage_law.rows.1.n_cal",
    "1,000": "coverage_law.rows.2.n_cal",
    "2,000": "settings.exp2.split_sizes.dgp.0",
    "500": "settings.exp2.split_sizes.dgp.1",
    "2,500": "settings.exp2.split_sizes.dgp.2",
    "5,000": "settings.exp2.split_sizes.dgp.3",
    "40": "settings.exp2.dgp_prevalence.3",
    "35": "settings.exp2.splits.ctg.0",
    "10": "settings.exp2.splits.ctg.1",
    "20": "settings.exp2.splits.ctg.3",
    "1.2": "settings.exp4.magnitudes.4",
    "2.4": "settings.exp4.magnitudes.6",
}
SMALL = {str(i) for i in range(10)}  # class indices, list and panel numbers, formulas
README_OTHER = SMALL | {"14", "2019", "4.0"}  # volume, year, licence of the KTAS paper
REPORT_OTHER = SMALL


def _summary() -> dict[str, Any]:
    return build_summary(_load())


def _matches(numeral: str, value: float) -> bool:
    text = numeral.replace(",", "")
    digits = len(text.split(".")[1]) if "." in text else 0
    return any(f"{abs(v):.{digits}f}" == text for v in (value, 100 * value))


def _resolve(key: str, flat: dict[str, float]) -> float:
    return 1 - flat[key[4:]] if key.startswith("1 - ") else flat[key]


def _numerals(text: str) -> Iterator[tuple[str, str]]:
    for m in NUMERAL.finditer(text):
        yield m.group(), " ".join(text[max(0, m.start() - 40):m.end() + 30].split())


def _check_typed(name: str, text: str, keys: dict[str, str], other: set[str],
                 flat: dict[str, float]) -> list[str]:
    errors = []
    for numeral, context in _numerals(text):
        if numeral in keys:
            if not _matches(numeral, _resolve(keys[numeral], flat)):
                errors.append(f"{name}: {numeral} differs from {keys[numeral]}: {context!r}")
        elif numeral not in other:
            errors.append(f"{name}: {numeral} is not traced to results/: {context!r}")
    return errors


def check_readme(summary: dict[str, Any]) -> list[str]:
    """The results table is current and every numeral in the prose is traced."""
    text = (ROOT / "README.md").read_text()
    table = find_readme_table(text)
    errors = [] if table == readme_table(summary) else [
        "README.md: results table is stale; run run_all.py --render-only"]
    prose = text.replace(table, "").split("## References")[0]
    prose = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)|e0216972", " ", prose, flags=re.S)
    unused = README_KEYS.keys() - {numeral for numeral, _ in _numerals(prose)}
    errors += [f"README.md: listed numeral {n} no longer appears" for n in sorted(unused)]
    return errors + _check_typed("README.md", prose, README_KEYS, README_OTHER, flatten(summary))


def check_report(summary: dict[str, Any]) -> list[str]:
    """``results.tex`` is current, its keys exist, and typed numerals are traced."""
    generated = tex_block(summary)
    errors = [] if (ROOT / "report" / "results.tex").read_text() == generated else [
        "report/results.tex is stale; run run_all.py --render-only"]
    known = set(re.findall(r"\\setres\{([^}]*)\}", generated))
    text = (ROOT / "report" / "report.tex").read_text()
    text = text.split(r"\begin{document}")[1].split(r"\begin{thebibliography}")[0]
    used = set(re.findall(r"\\res\{([^}]*)\}", text))
    for macro, suffixes in (("pmv", ("mean", "std")), ("pmse", ("mean.d4", "se.d4"))):
        for key in re.findall(rf"\\{macro}\{{([^}}]*)\}}", text):
            used |= {f"{key}.{s}" for s in suffixes}
    errors += [f"report.tex: unknown key {key}" for key in sorted(used - known)]
    layout = (r"\\(?:res|pmv|pmse|ref|eqref|label|cite\w*|setlength|resizebox|multicolumn)"
              r"(?:\{[^}]*\})+|\\includegraphics\[[^]]*\]\{[^}]*\}|(?<!\\)%.*")
    text = re.sub(layout, " ", text).replace("{,}", ",")
    return errors + _check_typed("report.tex", text, REPORT_KEYS, REPORT_OTHER, flatten(summary))


def check_documents() -> list[str]:
    """All static checks; an empty list means the documents pass."""
    summary = _summary()
    stored = json.loads((RESULTS / "summary.json").read_text())["results"]
    errors = [] if stored == summary else ["results/summary.json is stale"]
    return errors + check_readme(summary) + check_report(summary)


def _digests() -> dict[str, str]:
    files = [*RESULTS.glob("*.json"), *(ROOT / "figures").iterdir(),
             ROOT / "report" / "results.tex", ROOT / "README.md"]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def check_rerun() -> list[str]:
    """Repeat every experiment and compare all outputs byte by byte."""
    before = _digests()
    subprocess.run([sys.executable, str(ROOT / "experiments" / "run_all.py")], check=True)
    after = _digests()
    print(f"compared {len(after)} output files")
    return [f"{f}: changed by the rerun" for f in sorted(before.keys() | after.keys())
            if before.get(f) != after.get(f)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="also repeat all experiments")
    args = parser.parse_args()
    errors = check_documents() + (check_rerun() if args.rerun else [])
    print("\n".join(errors) if errors else "audit passed")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
