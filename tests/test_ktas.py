"""The KTAS study loader, checked against the published file."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from conformal_triage.data import KTAS_FORBIDDEN, Dataset, load_ktas

XLSX = Path(__file__).resolve().parents[1] / "datasets" / "ktas" / "pone.0216972.s001.xlsx"
SHA256 = "f631c951178799179d0fbd74fe979464b955ea1b426222bf015b163b8a24beb0"


def column(data: Dataset, name: str) -> np.ndarray:
    return data.x[:, data.feature_names.index(name)]


def test_stored_file_is_the_published_one() -> None:
    assert hashlib.sha256(XLSX.read_bytes()).hexdigest() == SHA256


def test_xlsx_loader_reproduces_the_expected_counts() -> None:
    three, five = load_ktas(XLSX), load_ktas(XLSX, levels=5)
    assert three.y.size == 1267
    assert np.bincount(five.y).tolist() == [26, 220, 487, 459, 75]
    assert np.bincount(three.y).tolist() == [246, 487, 534]
    assert three.hospital is not None and three.nurse is not None and three.text is not None
    assert np.bincount(three.hospital)[1:].tolist() == [688, 579]
    assert int(np.isnan(column(three, "SBP")).sum()) == 25
    assert int(column(three, "SBP_not_measured").sum()) == 25
    assert int(column(three, "NRS_pain_not_measured").sum()) == 556
    assert int(((three.y == 0) & (three.nurse != 0)).sum()) == 34
    assert len(three.text) == 1267 and all(three.text)


def test_forbidden_columns_never_reach_the_feature_matrix(tmp_path: Path) -> None:
    """Scrambling every excluded column must leave the inputs and labels unchanged."""
    frame = pd.read_excel(XLSX, dtype=str)
    frame.columns = [c.strip() for c in frame.columns]
    rng = np.random.default_rng(0)
    for name in (*KTAS_FORBIDDEN, "Saturation", "Group"):
        assert name in frame.columns
        frame[name] = frame[name].to_numpy()[rng.permutation(len(frame))]
    path = tmp_path / "scrambled.xlsx"
    frame.to_excel(path, index=False)
    clean, scrambled = load_ktas(XLSX), load_ktas(path)
    assert np.array_equal(clean.x, scrambled.x, equal_nan=True)
    assert clean.text == scrambled.text
    assert np.array_equal(clean.y, scrambled.y)
    excluded = (*KTAS_FORBIDDEN, "Saturation", "Group", "KTAS_expert")
    assert not any(n.startswith(excluded) for n in clean.feature_names)


def test_csv_copy_gives_the_same_inputs(tmp_path: Path) -> None:
    """A semicolon Latin-1 copy, where the Korean code becomes ``??``, parses identically."""
    path = tmp_path / "copy.csv"
    pd.read_excel(XLSX, dtype=str).to_csv(
        path, sep=";", index=False, encoding="latin-1", errors="replace"
    )
    original, copy = load_ktas(XLSX), load_ktas(path)
    assert np.array_equal(original.x, copy.x, equal_nan=True)
    assert np.array_equal(original.y, copy.y)
