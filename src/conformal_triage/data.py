"""Datasets, disjoint splits and seeded random streams.

Class index 0 is always the highest acuity.

References
----------
Ayres-de-Campos, Bernardes, Garrido, Marques-de-Sa and Pereira-Leite (2000). SisPorto 2.0:
    a program for automated analysis of cardiotocograms. J. Matern. Fetal Med. (UCI CTG)
Moon, Shim, Park and Park (2019). Triage accuracy and causes of mistriage using the Korean
    Triage and Acuity Scale. PLOS ONE.
Tibshirani, Foygel Barber, Candes and Ramdas (2019). Conformal prediction under covariate
    shift. NeurIPS. (exponential tilting)
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MASTER_SEED = 42


def child_rng(*key: int, seed: int = MASTER_SEED) -> np.random.Generator:
    """Independent generator identified by an integer key under the master seed.

    Streams are addressed by ``SeedSequence.spawn_key``, so a trial's stream does not depend
    on the number or order of other trials, and parallel runs match serial ones.
    """
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


@dataclass(frozen=True)
class Dataset:
    """A labelled triage dataset with ordered acuity classes.

    ``groups`` optionally gives a block label for rows that are not independent. ``text``,
    ``hospital`` and ``nurse`` are filled only by `load_ktas`: the free-text complaint, the
    site of the visit, and the triage nurse's level on the same scale as ``y``. The nurse
    level is a comparison, never an input.
    """

    name: str
    x: FloatArray
    y: IntArray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    high_acuity: tuple[int, ...]
    groups: IntArray | None = None
    text: tuple[str, ...] | None = None
    hospital: IntArray | None = None
    nurse: IntArray | None = None

    @property
    def n_classes(self) -> int:
        """Number of acuity levels."""
        return len(self.class_names)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitIndices:
    """Four pairwise disjoint index sets. Overlap raises at construction."""

    train: IntArray
    val: IntArray
    cal: IntArray
    test: IntArray

    def __post_init__(self) -> None:
        parts = self.as_dict()
        for name, idx in parts.items():
            if np.unique(idx).size != idx.size:
                raise ValueError(f"split {name!r} contains repeated indices")
        for (na, a), (nb, b) in combinations(parts.items(), 2):
            if np.intersect1d(a, b).size:
                raise ValueError(f"splits {na!r} and {nb!r} overlap")

    def as_dict(self) -> dict[str, IntArray]:
        """Return the splits by name."""
        return {"train": self.train, "val": self.val, "cal": self.cal, "test": self.test}


def _stratified_take(
    y: IntArray, idx: IntArray, fraction: float, rng: np.random.Generator
) -> tuple[IntArray, IntArray]:
    """Move ``round(fraction * n_c)`` indices of every class into the first part."""
    taken, rest = [], []
    for c in np.unique(y[idx]):
        members = rng.permutation(idx[y[idx] == c])
        m = int(round(fraction * members.size))
        taken.append(members[:m])
        rest.append(members[m:])
    return rng.permutation(np.concatenate(taken)), rng.permutation(np.concatenate(rest))


def make_splits(
    y: IntArray,
    rng: np.random.Generator,
    fractions: tuple[float, float, float, float] = (0.35, 0.10, 0.35, 0.20),
) -> SplitIndices:
    """Split into ``D_train``, ``D_val``, ``D_cal`` and ``D_test``.

    ``D_train`` and ``D_val`` are stratified by class. The remaining points are divided into
    ``D_cal`` and ``D_test`` by a uniform random permutation: stratifying that last cut would
    fix the class counts on both sides and break the exchangeability of calibration and test
    points that marginal conformal prediction relies on.
    """
    f = np.asarray(fractions, dtype=float)
    if (f <= 0).any() or abs(f.sum() - 1) > 1e-9:
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")
    everything = np.arange(y.size)
    train, rest = _stratified_take(y, everything, f[0], rng)
    val, pool = _stratified_take(y, rest, f[1] / (1 - f[0]), rng)
    n_cal = int(round(pool.size * f[2] / (f[2] + f[3])))
    return SplitIndices(train, val, pool[:n_cal], pool[n_cal:])


def make_grouped_splits(
    groups: IntArray,
    rng: np.random.Generator,
    fractions: tuple[float, float, float, float] = (0.35, 0.10, 0.35, 0.20),
) -> SplitIndices:
    """Split whole groups, so that no block contributes rows to two splits.

    Groups are assigned in random order until each split holds its share of rows.
    """
    order = rng.permutation(np.unique(groups))
    sizes = np.array([np.sum(groups == g) for g in order])
    position = (np.cumsum(sizes) - sizes / 2) / sizes.sum()
    part = np.searchsorted(np.cumsum(fractions)[:-1], position, side="right")
    rows = [np.flatnonzero(np.isin(groups, order[part == j])) for j in range(4)]
    return SplitIndices(*rows)


# --------------------------------------------------------------------------------------
# Benchmark A: UCI Cardiotocography
# --------------------------------------------------------------------------------------

CTG_OPENML_ID = 1560
# OpenML names the columns V1..V35. The names below were recovered by comparing every column
# with the "Raw Data" sheet of the original UCI file (CTG.xls); V5..V25 are the 21
# diagnostic features. V1 is a one-to-one code for the acquisition date (48 dates). The UCI
# file also names 352 source recordings, each made on a single date; overlapping segments of
# one recording are separate rows, so rows are not independent patients.
CTG_FEATURES = (
    "LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV", "DL", "DS", "DP", "Width", "Min",
    "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency",
)
_CTG_COUNTS = {1: 1655, 2: 295, 3: 176}
CTG_METADATA = {
    "openml_id": CTG_OPENML_ID,
    "openml_id_without_acuity_label": 1466,
    "dropped_leaking_columns": 10,
    # The OpenML files omit the recording name, so this count cannot be computed here.
    "recordings": 352,
    "recordings_source": "distinct FileName values, sheet Raw Data of CTG.xls, UCI dataset 193",
}


def load_ctg(cache_dir: str | Path = "data") -> Dataset:
    """Load UCI Cardiotocography with the fetal-state label as three acuity classes.

    OpenML holds two versions with identical features. ``data_id=1466`` has only the 10-class
    morphologic pattern as its target; ``data_id=1560`` has the fetal state (1 normal,
    2 suspect, 3 pathologic) and is the one used here. Labels are remapped ``{3: 0, 2: 1,
    1: 2}``.

    Columns V26..V35 are indicators of the morphologic pattern assigned by the same experts
    who assigned the fetal state, and they nearly determine it. They are dropped, as are the
    date code and segment boundaries (V1..V3) and V4, a duplicate of V5. The date code is
    kept in ``groups``: blocks of equal date contain whole recordings.

    The selected columns are cached in ``cache_dir/ctg.csv``; later calls need no network.
    """
    import pandas as pd

    cache = Path(cache_dir) / "ctg.csv"
    if not cache.exists():
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=CTG_OPENML_ID, as_frame=True, parser="liac-arff")
        raw, target = bunch.data, bunch.target.astype(int)
        frame = pd.DataFrame(
            {name: raw[f"V{i}"].astype(float) for i, name in enumerate(CTG_FEATURES, start=5)}
        )
        frame.insert(0, "date_code", raw["V1"].astype(int))
        frame["NSP"] = target
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    frame = pd.read_csv(cache)
    counts = frame["NSP"].value_counts().to_dict()
    if counts != _CTG_COUNTS:
        raise ValueError(f"unexpected CTG class counts {counts}; delete {cache} and retry")
    x = frame[list(CTG_FEATURES)].to_numpy(dtype=np.float64)
    y = (3 - frame["NSP"].to_numpy()).astype(np.int64)
    groups = frame["date_code"].to_numpy(dtype=np.int64)
    return Dataset(
        "UCI CTG", x, y, CTG_FEATURES, ("Pathologic", "Suspect", "Normal"), (0,), groups
    )


# --------------------------------------------------------------------------------------
# Benchmark B: synthetic acuity data with a known covariate-shift density ratio
# --------------------------------------------------------------------------------------

_DGP_FEATURES = (
    "age", "shock_index", "spo2_deficit", "fever", "pain_mental", "noisy_subgroup",
)


class ClinicalShiftDGP:
    """Five-level triage generator with exact exponential covariate tilting.

    Covariates (standardized units):

    * ``x[0:5]`` (age, shock index, SpO2 deficit, fever, pain/mental score) follow
      N(0, Σ) with exchangeable correlation ``rho``;
    * ``x[5]`` is a Bernoulli(``p_noisy``) subgroup flag, independent of the rest, marking
      records with regional or transcription noise.

    Labels follow a heteroscedastic ordered probit on a latent severity,

    ::

        Z | x  ~  Normal( a_g · θ·x[0:5],  σ_g² · exp(2γ·age) )

    with a weaker signal and larger noise in the flagged subgroup, and noise that grows with
    age (atypical presentation in older patients). Level 0 is the largest Z. The cutpoints
    are solved by Gauss-Hermite quadrature so that the source class marginals equal
    ``prevalence``. The heteroscedasticity is deliberate: it makes difficulty depend on the
    covariates being shifted, without which a covariate shift need not harm coverage.

    Tilting: p̃(x) ∝ p(x) · exp(β·x) has the closed form
    N(Σβ[0:5], Σ) times a Bernoulli with odds multiplied by
    exp(β[5]). Shifted data are therefore sampled exactly, P(Y | X) is
    unchanged, and w*(x) = exp(β·x) is the density ratio up to a constant.
    """

    theta = np.array([0.35, 0.45, 0.40, 0.20, 0.45])
    rho = 0.2
    p_noisy = 0.2
    signal = np.array([1.0, 0.6])
    noise = np.array([0.35, 0.55])
    age_noise = 0.35
    prevalence = np.array([0.03, 0.07, 0.25, 0.40, 0.25])
    class_names = ("Resuscitation", "Emergent", "Urgent", "Less urgent", "Non-urgent")
    high_acuity = (0, 1)

    def __init__(self) -> None:
        d = self.theta.size
        self.sigma = (1 - self.rho) * np.eye(d) + self.rho * np.ones((d, d))
        self._chol = np.linalg.cholesky(self.sigma)
        self.n_classes = self.prevalence.size
        self.dim = d + 1
        self.cutpoints = self._solve_cutpoints()

    def _solve_cutpoints(self) -> FloatArray:
        """Decreasing cutpoints c_0 > ... > c_{K-2} with P(Z > c_j) = cumulative prevalence."""
        nodes, w = np.polynomial.hermite_e.hermegauss(80)
        w = w / w.sum()
        age, other = np.meshgrid(nodes, nodes, indexing="ij")
        weight = np.outer(w, w)
        cov = float(self.sigma[0] @ self.theta)
        residual = float(np.sqrt(self.theta @ self.sigma @ self.theta - cov**2))
        lin = cov * age + residual * other

        def exceedance(c: float) -> float:
            total = 0.0
            for g, pg in enumerate((1 - self.p_noisy, self.p_noisy)):
                sd = self.noise[g] * np.exp(self.age_noise * age)
                total += pg * float(np.sum(weight * ndtr((self.signal[g] * lin - c) / sd)))
            return total

        targets = np.cumsum(self.prevalence)[:-1]
        return np.array([brentq(lambda c, t=t: exceedance(c) - t, -20, 20) for t in targets])

    def _tilt(self, beta: ArrayLike | None) -> FloatArray:
        if beta is None:
            return np.zeros(self.dim)
        b = np.asarray(beta, dtype=np.float64)
        if b.shape != (self.dim,):
            raise ValueError(f"beta must have shape ({self.dim},), got {b.shape}")
        return b

    def sample_x(
        self, n: int, rng: np.random.Generator, beta: ArrayLike | None = None
    ) -> FloatArray:
        """Draw covariates from the source (``beta`` None) or the tilted distribution."""
        b = self._tilt(beta)
        gauss = rng.standard_normal((n, self.dim - 1)) @ self._chol.T + self.sigma @ b[:-1]
        odds = self.p_noisy / (1 - self.p_noisy) * np.exp(b[-1])
        flag = rng.random(n) < odds / (1 + odds)
        return np.column_stack([gauss, flag.astype(np.float64)])

    def posterior(self, x: FloatArray) -> FloatArray:
        """True conditional class probabilities P(Y = y | x)."""
        g = x[:, -1].astype(int)
        mean = self.signal[g] * (x[:, :-1] @ self.theta)
        sd = self.noise[g] * np.exp(self.age_noise * x[:, 0])
        exceed = ndtr((mean[:, None] - self.cutpoints[None, :]) / sd[:, None])
        padded = np.column_stack([np.zeros(len(x)), exceed, np.ones(len(x))])
        return np.diff(padded, axis=1)

    def sample_y(self, x: FloatArray, rng: np.random.Generator) -> IntArray:
        """Draw labels from P(Y | x), which is the same under every tilt."""
        cdf = np.cumsum(self.posterior(x), axis=1)[:, :-1]
        return np.asarray((rng.random(len(x))[:, None] > cdf).sum(axis=1), dtype=np.int64)

    def sample(
        self, n: int, rng: np.random.Generator, beta: ArrayLike | None = None
    ) -> tuple[FloatArray, IntArray]:
        """Draw ``(X, Y)``."""
        x = self.sample_x(n, rng, beta)
        return x, self.sample_y(x, rng)

    def density_ratio(self, x: FloatArray, beta: ArrayLike) -> FloatArray:
        """Oracle ratio w*(x) = exp(β·x), up to its normalizing constant."""
        return np.asarray(np.exp(np.asarray(x) @ self._tilt(beta)), dtype=np.float64)

    def asymptotic_ess_fraction(self, beta: ArrayLike) -> float:
        """Limit of n_eff / n = E[w]² / E[w²] under the source distribution.

        For the Gaussian block this equals exp(−βᵀΣβ).
        """
        b = self._tilt(beta)
        gauss = float(np.exp(-b[:-1] @ self.sigma @ b[:-1]))
        p, t = self.p_noisy, float(np.exp(b[-1]))
        return gauss * (1 - p + p * t) ** 2 / (1 - p + p * t**2)


def generate_clinical_shift_data(
    n: int, rng: np.random.Generator, beta: ArrayLike | None = None
) -> Dataset:
    """Draw ``n`` points from `ClinicalShiftDGP`, optionally under the tilt ``beta``."""
    dgp = ClinicalShiftDGP()
    x, y = dgp.sample(n, rng, beta)
    return Dataset("Clinical DGP", x, y, _DGP_FEATURES, dgp.class_names, dgp.high_acuity)


# --------------------------------------------------------------------------------------
# Benchmark C: Korean Triage and Acuity Scale, real emergency department visits
# --------------------------------------------------------------------------------------

_KTAS_NUMERIC = ("Age", "NRS_pain", "SBP", "DBP", "HR", "RR", "BT")
_KTAS_CATEGORICAL = ("Sex", "Arrival mode", "Injury", "Mental")
_KTAS_LABEL = "KTAS_expert"

# Study inputs (docs/PROTOCOL.md). Codes are fixed by the codebook, not learned from the rows.
_KTAS_VALUES = ("Age", "NRS_pain", "SBP", "DBP", "HR", "RR", "BT")
_KTAS_CODES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "Sex": ((1, 2), (2,)),
    "Arrival mode": ((1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 4, 5, 6, 7)),
    "Injury": ((1, 2), (2,)),
    "Mental": ((1, 2, 3, 4), (1, 2, 3, 4)),
    "Pain": ((0, 1, 2), (1,)),
}
KTAS_CLASSES = {
    3: ("High", "Urgent", "Lower"),
    5: ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5"),
}
KTAS_FORBIDDEN = (
    "KTAS_RN", "Diagnosis in ED", "Disposition", "Error_group", "Length of stay_min",
    "KTAS duration_min", "mistriage",
)


def _read_ktas_frame(path: str | Path) -> Any:
    """Read the published XLSX, or a CSV copy of it, as a table of strings."""
    import pandas as pd

    if Path(path).suffix.lower() == ".xlsx":
        frame = pd.read_excel(path, dtype=str)
    else:
        text = Path(path).read_bytes().decode("latin-1")
        sep = ";" if text.split("\n", 1)[0].count(";") > 3 else ","
        frame = pd.read_csv(StringIO(text), sep=sep, dtype=str)
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def load_ktas_csv(path: str | Path) -> Dataset:
    """Five-level parser with zero-filled missing values and no free text.

    Reads the XLSX or a semicolon-separated Latin-1 CSV copy. `load_ktas` is the loader of
    the study protocol; this one is kept for existing users. The
    expert label ``KTAS_expert`` in 1..5 becomes 0..4. Missing numeric values are left as a
    0 with an accompanying ``<name>_missing`` indicator, which uses no information from other
    rows and therefore cannot leak across splits. Diagnosis, disposition, length of stay and
    the nurse's own KTAS level are excluded because they are recorded at or after triage.
    """
    import pandas as pd

    frame = _read_ktas_frame(path)
    missing = [c for c in (*_KTAS_NUMERIC, *_KTAS_CATEGORICAL, _KTAS_LABEL)
               if c not in frame.columns]
    if missing:
        raise ValueError(f"KTAS file lacks columns {missing}")

    def numeric(column: str) -> FloatArray:
        cleaned = frame[column].str.strip().str.replace(",", ".", regex=False)
        return np.asarray(pd.to_numeric(cleaned, errors="coerce"), dtype=np.float64)

    label = numeric(_KTAS_LABEL)
    keep = np.isin(label, [1, 2, 3, 4, 5])
    columns: list[FloatArray] = []
    names: list[str] = []
    for col in _KTAS_NUMERIC:
        v = numeric(col)
        columns += [np.nan_to_num(v, nan=0.0), np.isnan(v).astype(float)]
        names += [col, f"{col}_missing"]
    for col in _KTAS_CATEGORICAL:
        codes = numeric(col)
        for level in np.unique(codes[~np.isnan(codes)]):
            columns.append((codes == level).astype(float))
            names.append(f"{col}={level:g}")
    x = np.column_stack(columns)[keep]
    y = (label[keep] - 1).astype(np.int64)
    levels = ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5")
    return Dataset("KTAS", x, y, tuple(names), levels, (0, 1))


def load_ktas(path: str | Path, levels: int = 3) -> Dataset:
    """The KTAS study data of docs/PROTOCOL.md: the XLSX of Moon et al. (2019) or a CSV copy.

    Only the columns listed here are read into ``x`` and ``text``. Columns in
    ``KTAS_FORBIDDEN`` are recorded after triage or give away the answer. ``Saturation`` and
    ``Group`` are left out as inputs because they identify the hospital.

    Missing numeric values stay NaN, with a ``<name>_not_measured`` indicator. Imputation and
    scaling belong to the model and must be fitted on the training split.

    Parameters
    ----------
    path : str or Path
        ``pone.0216972.s001.xlsx`` or a CSV copy.
    levels : {3, 5}
        3 merges the expert's KTAS levels into high (1, 2), urgent (3) and lower (4, 5).
        5 keeps them.

    Returns
    -------
    Dataset
        ``text`` holds the chief complaint, ``hospital`` the ``Group`` code (1 local,
        2 regional) and ``nurse`` the level given by the triage nurse.
    """
    import pandas as pd

    if levels not in KTAS_CLASSES:
        raise ValueError(f"levels must be 3 or 5, got {levels}")
    frame = _read_ktas_frame(path)
    needed = (*_KTAS_VALUES, *_KTAS_CODES, "Chief_complain", "Group", "KTAS_RN", _KTAS_LABEL)
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"KTAS file lacks columns {missing}")

    def numeric(column: str) -> FloatArray:
        cleaned = frame[column].str.strip().str.replace(",", ".", regex=False)
        return np.asarray(pd.to_numeric(cleaned, errors="coerce"), dtype=np.float64)

    def coded(column: str, allowed: tuple[int, ...]) -> IntArray:
        v = numeric(column)
        if not np.isin(v, allowed).all():
            raise ValueError(f"column {column!r} has values outside {allowed}")
        return v.astype(np.int64)

    columns: list[FloatArray] = []
    names: list[str] = []
    for col in _KTAS_VALUES:
        v = numeric(col)
        columns.append(v)
        names.append(col)
        if col != "Age":
            columns.append(np.isnan(v).astype(float))
            names.append(f"{col}_not_measured")
    for col, (allowed, used) in _KTAS_CODES.items():
        codes = coded(col, allowed)
        for level in used:
            columns.append((codes == level).astype(float))
            names.append(f"{col}={level}")

    def to_class(column: str) -> IntArray:
        ktas = coded(column, (1, 2, 3, 4, 5))
        if levels == 5:
            return ktas - 1
        return np.searchsorted([2, 3], ktas).astype(np.int64)

    return Dataset(
        "KTAS",
        np.column_stack(columns),
        to_class(_KTAS_LABEL),
        tuple(names),
        KTAS_CLASSES[levels],
        (0,) if levels == 3 else (0, 1),
        text=tuple(str(s).strip() for s in frame["Chief_complain"].fillna("")),
        hospital=coded("Group", (1, 2)),
        nurse=to_class("KTAS_RN"),
    )
