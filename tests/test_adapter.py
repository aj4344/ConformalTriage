"""End-to-end check of the adapter on synthetic exports in both formats."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from conformal_triage.data import ClinicalShiftDGP, child_rng

_PATH = Path(__file__).resolve().parents[1] / "adapters" / "healstation_adapter.py"
_SPEC = importlib.util.spec_from_file_location("healstation_adapter", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
adapter = importlib.util.module_from_spec(_SPEC)
sys.modules["healstation_adapter"] = adapter
_SPEC.loader.exec_module(adapter)


def _rows(n: int) -> list[dict[str, object]]:
    dgp = ClinicalShiftDGP()
    x, y = dgp.sample(n, child_rng(920))
    p = dgp.posterior(x)
    return [
        {"case_id": f"c{i}", "true_acuity": int(y[i]) + 1,
         **{f"prob_{c}": float(p[i, c]) for c in range(5)},
         "subgroup": "noisy" if x[i, -1] else "clean"}
        for i in range(n)
    ]


def test_csv_and_json_agree_and_small_strata_saturate(tmp_path: Path) -> None:
    """72 cases: the rare classes cannot reach alpha = 0.1, and the report says so."""
    rows = _rows(72)
    with (tmp_path / "e.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "e.json").write_text(json.dumps(rows))
    reports = []
    for ext in ("csv", "json"):
        out = tmp_path / f"{ext}.out"
        assert adapter.main(["--input", str(tmp_path / f"e.{ext}"), "--label-base", "1",
                             "--high-acuity", "0", "1", "--output", str(out)]) == 0
        reports.append(json.loads(out.read_text()))
    assert reports[0] == reports[1]
    report = reports[0]
    assert report["n_calibration"] == report["n_evaluation"] == 36
    for entry in report["classes"]:
        assert entry["saturated"] == (entry["n_calibration"] < 9)
        assert (entry["threshold"] == "inf") == entry["saturated"]
    assert report["classes"][0]["saturated"]
    assert all(0 in case["set"] and case["route"] == "ALERT" for case in report["cases"])


def test_calibrated_export_covers_every_class(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text(json.dumps(_rows(8000)))
    out = tmp_path / "o.json"
    adapter.main(["--input", str(tmp_path / "e.json"), "--label-base", "1", "--output", str(out)])
    report = json.loads(out.read_text())
    for entry in report["classes"]:
        # The true miscoverage is near 0.1, so the 95% upper bound must not fall below it by
        # more than calibration noise.
        assert entry["miscoverage"]["clopper_pearson_ucb"] > 0.08
        assert abs(entry["miscoverage"]["rate"] - 0.1) < 0.08
    assert np.isclose(sum(report["routing"][f"{r}_rate"] for r in
                          ("auto", "alert", "escalate")), 1.0)
