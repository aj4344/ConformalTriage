"""Split disjointness and isolation of all tuning steps from calibration and test data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conformal_triage.data import (
    ClinicalShiftDGP,
    SplitIndices,
    child_rng,
    load_ktas_csv,
    make_grouped_splits,
    make_splits,
)
from conformal_triage.models import fit_base_pipeline
from conformal_triage.scores import select_raps_hyperparameters

DGP = ClinicalShiftDGP()


def test_zero_data_leakage() -> None:
    """Splits are disjoint and exhaustive, and tuning ignores corrupted D_cal and D_test."""
    x, y = DGP.sample(2500, child_rng(910))
    splits = make_splits(y, child_rng(911))
    parts = splits.as_dict()
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert set(parts[a]).isdisjoint(parts[b])
    assert sorted(np.concatenate(list(parts.values()))) == list(range(y.size))

    x_bad, y_bad = x.copy(), y.copy()
    held_out = np.concatenate([splits.cal, splits.test])
    x_bad[held_out] = np.nan  # any read of these rows would raise or change the fit
    y_bad[held_out] = 0

    def tune(xx: np.ndarray, yy: np.ndarray) -> tuple:
        model = fit_base_pipeline("logistic", xx, yy, splits, 5)
        chosen = select_raps_hyperparameters(
            model.predict_proba(xx[splits.val]), yy[splits.val], 0.1, child_rng(912)
        )
        return model.scaler.temperature_, chosen, model.predict_proba(x[splits.test])

    clean, corrupted = tune(x, y), tune(x_bad, y_bad)
    assert clean[0] == corrupted[0]
    assert clean[1] == corrupted[1]
    assert np.array_equal(clean[2], corrupted[2])


def test_overlapping_splits_are_rejected() -> None:
    a = np.arange
    with pytest.raises(ValueError, match="overlap"):
        SplitIndices(a(0, 10), a(10, 20), a(19, 30), a(30, 40))
    with pytest.raises(ValueError, match="repeated"):
        SplitIndices(np.array([1, 1]), a(10, 20), a(20, 30), a(30, 40))


def test_split_stratification_and_reproducibility() -> None:
    _, y = DGP.sample(4000, child_rng(913))
    s1, s2 = make_splits(y, child_rng(914)), make_splits(y, child_rng(914))
    assert all(np.array_equal(a, b) for a, b in
               zip(s1.as_dict().values(), s2.as_dict().values(), strict=True))
    base = np.bincount(y, minlength=5) / y.size
    train = np.bincount(y[s1.train], minlength=5) / s1.train.size
    assert np.abs(base - train).max() < 0.002


def test_ktas_parser_on_file_with_documented_format(tmp_path: Path) -> None:
    """Parser check on a hand-written file in the published layout (not real patient data)."""
    header = ("Group;Sex;Age;Patients number per hour;Arrival mode;Injury;Chief_complain;Mental;"
              "Pain;NRS_pain;SBP;DBP;HR;RR;BT;Saturation;KTAS_RN;Diagnosis in ED;Disposition;"
              "KTAS_expert;Error_group;Length of stay_min;KTAS duration_min;mistriage")
    rows = [
        "2;2;71;3;3;2;a;1;1;2;160;100;84;18;36,6;100;2;d;1;4;2;86;5,00;1",
        "1;1;56;12;3;2;b;1;1;2;137;75;60;20;36.5;;4;d;1;4;0;64;3,95;0",
        "2;1;68;8;2;2;c;4;0;#BO\u00de!;??;80;102;20;36.6;98;1;d;2;1;0;862;1,00;0",
    ]
    path = tmp_path / "ktas.csv"
    path.write_bytes("\n".join([header, *rows]).encode("latin-1"))
    data = load_ktas_csv(path)
    col = {name: data.x[:, i] for i, name in enumerate(data.feature_names)}
    assert data.y.tolist() == [3, 3, 0]
    assert col["BT"].tolist() == [36.6, 36.5, 36.6]
    assert col["SBP_missing"].tolist() == [0, 0, 1]
    assert col["NRS_pain_missing"].tolist() == [0, 0, 1]
    assert not any("KTAS" in n or "Diagnosis" in n for n in data.feature_names)


def test_grouped_splits_keep_blocks_together() -> None:
    groups = child_rng(915).integers(0, 40, 1500)
    splits = make_grouped_splits(groups, child_rng(916))
    owners = [set(groups[idx]) for idx in splits.as_dict().values()]
    assert sum(len(o) for o in owners) == np.unique(groups).size
    assert sum(idx.size for idx in splits.as_dict().values()) == groups.size
