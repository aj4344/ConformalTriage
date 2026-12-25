"""Shared experiment plumbing: dataset specs, seeded trials, aggregation and plot style."""

from __future__ import annotations

import json
import logging
import math
import platform
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from joblib import Parallel, delayed

from conformal_triage.data import (
    MASTER_SEED,
    ClinicalShiftDGP,
    Dataset,
    SplitIndices,
    child_rng,
    generate_clinical_shift_data,
    load_ctg,
    load_ktas,
    load_ktas_csv,
    make_splits,
)
from conformal_triage.models import (
    BaseClassifier,
    ModelName,
    TriageFeaturizer,
    fit_base_pipeline,
    fit_penalized_logistic,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES, DATA = ROOT / "results", ROOT / "figures", ROOT / "data"
KTAS_XLSX = ROOT / "datasets" / "ktas" / "pone.0216972.s001.xlsx"

N_TRIALS = 200
ALPHA = 0.10

# First element of every spawn key; keeps the streams of the experiments apart.
STREAM_BETA, STREAM_TRIAL, STREAM_METHOD, STREAM_SHIFT, STREAM_COHORT = 1, 2, 3, 4, 5
STREAM_TRANSFER, STREAM_BOOTSTRAP = 6, 7

# Okabe and Ito colorblind-safe palette. Colour follows the method in every figure.
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F",
}


def set_style() -> None:
    """Serif, Computer Modern-compatible style with light grid lines."""
    # The cmr10 font has 1980s timestamps, which fontTools reports on every PDF export.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#D9D9D9",
        "grid.linewidth": 0.5, "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def save_figure(fig: plt.Figure, name: str) -> None:
    """Write the figure as PDF and 300 DPI PNG without timestamps, so reruns are identical."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def _clean(obj: Any) -> Any:
    """Convert numpy types and round floats to 8 digits; NaN becomes null."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 8) if math.isfinite(obj) else None
    return obj


def save_results(name: str, config: dict[str, Any], results: Any) -> dict[str, Any]:
    """Write ``results/<name>.json`` with seed, configuration and library versions."""
    payload = _clean({
        "metadata": {
            "experiment": name, "master_seed": MASTER_SEED, "config": config,
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            },
        },
        "results": results,
    })
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload["results"]


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Mean, standard deviation and standard error over trials, ignoring NaN."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"mean": math.nan, "std": math.nan, "se": math.nan, "n": 0}
    std = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {"mean": float(v.mean()), "std": std, "se": std / math.sqrt(v.size), "n": v.size}


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of flat metric dictionaries; list-valued metrics go elementwise."""
    out: dict[str, Any] = {}
    for key in records[0]:
        values = [r[key] for r in records]
        if isinstance(values[0], (list, tuple, np.ndarray)):
            out[key] = [summarize(col) for col in np.asarray(values, dtype=float).T]
        else:
            out[key] = summarize(values)
    return out


def _quiet(fn: Callable[..., Any], *args: Any) -> Any:
    # Saturated strata are counted in the results; one log line per trial adds nothing.
    logging.getLogger("conformal_triage.predictors").setLevel(logging.ERROR)
    return fn(*args)


def parallel(fn: Callable[..., Any], jobs: Sequence[tuple[Any, ...]]) -> list[Any]:
    """Run ``fn(*job)`` over jobs in worker processes; order is preserved."""
    with_threads = Parallel(n_jobs=-1, backend="loky", inner_max_num_threads=1)
    return list(with_threads(delayed(_quiet)(fn, *job) for job in jobs))


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """How a benchmark is sampled and split, and its clinical risk levels."""

    key: str
    title: str
    model: ModelName
    fractions: tuple[float, float, float, float]
    alpha_clinical: tuple[float, ...]
    index: int
    n_synthetic: int | None = None


SPECS = {
    # 35% of CTG goes to calibration so that the pathologic stratum (about 61 points) stays
    # above the 49 needed for a finite threshold at alpha = 0.02.
    "ctg": Spec("ctg", "UCI CTG", "gbdt", (0.35, 0.10, 0.35, 0.20), (0.02, 0.05, 0.10), 0),
    "dgp": Spec("dgp", "Clinical DGP", "logistic", (0.20, 0.05, 0.25, 0.50),
                (0.02, 0.02, 0.05, 0.10, 0.10), 1, 10_000),
    "ktas": Spec("ktas", "KTAS", "logistic", (0.35, 0.10, 0.35, 0.20),
                 (0.02, 0.02, 0.05, 0.10, 0.10), 2),
    # The study of docs/PROTOCOL.md on the published XLSX. "ktas" above is the older five-level CSV
    # option without text; it stays available and is not used for any reported number.
    "ktas3": Spec("ktas3", "Emergency patients", "logistic", (0.35, 0.10, 0.35, 0.20),
                  (0.02, 0.05, 0.10), 3),
    "ktas5": Spec("ktas5", "Emergency patients, five levels", "logistic",
                  (0.35, 0.10, 0.35, 0.20), (0.02, 0.02, 0.05, 0.10, 0.10), 4),
}
KTAS_LEVELS = {"ktas3": 3, "ktas5": 5}


def shown_title(title: str) -> str:
    """Name for readers. Result files keep the old title, so they stay identical."""
    return {"Clinical DGP": "Simulated data"}.get(title, title)


def available_datasets() -> list[str]:
    """Dataset keys to run; KTAS only if ``data/ktas.csv`` is present."""
    keys = ["ctg", "dgp"]
    if (DATA / "ktas.csv").exists():
        keys.append("ktas")
    return keys


@lru_cache(maxsize=4)
def _load_fixed(key: str) -> Dataset:
    if key in KTAS_LEVELS:
        return load_ktas(KTAS_XLSX, KTAS_LEVELS[key])
    return load_ctg(DATA) if key == "ctg" else load_ktas_csv(DATA / "ktas.csv")


def trial_dataset(key: str, trial: int) -> tuple[Dataset, SplitIndices]:
    """Data and split for one trial: a new split of a fixed dataset, or a new DGP draw."""
    spec = SPECS[key]
    rng = child_rng(STREAM_TRIAL, spec.index, trial)
    if spec.n_synthetic:
        data = generate_clinical_shift_data(spec.n_synthetic, rng)
    else:
        data = _load_fixed(key)
    return data, make_splits(data.y, rng, spec.fractions)


@dataclass(frozen=True)
class Trial:
    """Probabilities and labels on the tuning, calibration and test splits of one trial."""

    data: Dataset
    splits: SplitIndices
    model: BaseClassifier
    p_val: np.ndarray
    y_val: np.ndarray
    p_cal: np.ndarray
    y_cal: np.ndarray
    p_test: np.ndarray
    y_test: np.ndarray


def fit_ktas_model(
    data: Dataset, sp: SplitIndices, use_text: bool = True
) -> tuple[Dataset, BaseClassifier]:
    """Preprocess and fit as in docs/PROTOCOL.md, sections 4 and 5.

    The preprocessor is fitted on ``sp.train`` and the penalty and temperature on ``sp.val``.
    The returned dataset has the model's input matrix in ``x`` for every row.
    """
    assert data.text is not None
    text = np.array(data.text, dtype=object)
    featurizer = TriageFeaturizer().fit(data.x[sp.train], text[sp.train] if use_text else None)
    x = featurizer.transform(data.x, text if use_text else None)
    clf = fit_penalized_logistic(x[sp.train], data.y[sp.train], x[sp.val], data.y[sp.val],
                                 data.n_classes)
    return replace(data, x=x), clf


def prepare_trial(key: str, trial: int, model: ModelName | None = None) -> Trial:
    """Fit the base model on D_train and D_val and score the three other splits."""
    data, sp = trial_dataset(key, trial)
    if key in KTAS_LEVELS:
        if model is not None:
            raise ValueError("the KTAS study has one model family, see docs/PROTOCOL.md")
        data, clf = fit_ktas_model(data, sp)
    else:
        clf = fit_base_pipeline(model or SPECS[key].model, data.x, data.y, sp, data.n_classes,
                                trial)
    return Trial(
        data, sp, clf,
        clf.predict_proba(data.x[sp.val]), data.y[sp.val],
        clf.predict_proba(data.x[sp.cal]), data.y[sp.cal],
        clf.predict_proba(data.x[sp.test]), data.y[sp.test],
    )


def method_rng(key: str, trial: int, method: int) -> np.random.Generator:
    """Stream for the randomization of one method in one trial."""
    return child_rng(STREAM_METHOD, SPECS[key].index, trial, method)


__all__ = [
    "ALPHA", "DATA", "FIGURES", "KTAS_XLSX", "N_TRIALS", "OKABE_ITO", "RESULTS", "ROOT", "SPECS",
    "STREAM_BETA", "STREAM_BOOTSTRAP", "STREAM_COHORT", "STREAM_SHIFT", "STREAM_TRANSFER",
    "ClinicalShiftDGP", "Spec", "Trial",
    "available_datasets", "child_rng", "fit_ktas_model", "method_rng", "parallel", "prepare_trial",
    "save_figure", "save_results", "set_style", "shown_title", "summarize", "summarize_records",
    "trial_dataset",
]
