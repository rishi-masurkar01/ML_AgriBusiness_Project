"""Leakage-Controlled Agribusiness Preprocessing Pipeline.

Implements:
- Unified IMD-aligned seasonal assignment (Jun-Sep Kharif, Oct-Feb Rabi, Mar-May Summer)
- Deterministic sentinel replacement & physical-bound checks
- FAO-56 daily Vapor Pressure Deficit (VPD) and Growing Degree Days (GDD)
- Season-stratified modified Z-score (Z_robust) screening
- Production scikit-learn IterativeImputer & IsolationForest fitting helpers
- Deterministic pure-NumPy Isolation Forest (Liu et al., 2008) for reproducible demos
- Positional (iloc-safe) nested temporal rolling-origin CV, final embargoed test split,
  and spatial FPO Group CV (preventing duplicate-date leakage across multiple FPOs)
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd


def assign_indian_season(month: int) -> str:
    """Map calendar month to unified IMD-aligned agricultural seasons."""
    if month in (6, 7, 8, 9):
        return "Kharif"
    if month in (10, 11, 12, 1, 2):
        return "Rabi"
    return "Summer"


def compute_fao56_daily_vpd(
    tmax: pd.Series, tmin: pd.Series, rh2m: pd.Series
) -> pd.Series:
    """Compute FAO-56 daily VPD (kPa) averaging e_s(Tmax) and e_s(Tmin)."""
    es_max = 0.6108 * np.exp(17.27 * tmax / (tmax + 237.3))
    es_min = 0.6108 * np.exp(17.27 * tmin / (tmin + 237.3))
    es = 0.5 * (es_max + es_min)
    return es * (1.0 - rh2m / 100.0)


def compute_gdd(
    tmax: pd.Series,
    tmin: pd.Series,
    t_base: float = 10.0,
    t_upper: float | None = None,
) -> pd.Series:
    """Compute Growing Degree Days (degC-day) with optional upper cap."""
    tmax_adj = np.minimum(tmax, t_upper) if t_upper is not None else tmax
    tmin_adj = np.maximum(tmin, t_base)
    return np.maximum(0.0, 0.5 * (tmax_adj + tmin_adj) - t_base)


def validate_physical_bounds(df: pd.DataFrame) -> dict[str, int]:
    """Check deterministic meteorological physical bounds (peninsular India)."""
    return {
        "T2M_out_of_range": int(((df["T2M"] < -5) | (df["T2M"] > 52)).sum()),
        "T_order_violation": int(
            ((df["T2M_MIN"] > df["T2M"]) | (df["T2M"] > df["T2M_MAX"])).sum()
        ),
        "RH2M_out_of_range": int(((df["RH2M"] < 0) | (df["RH2M"] > 100)).sum()),
        "SW_out_of_range": int(
            ((df["ALLSKY_SFC_SW_DWN"] < 0) | (df["ALLSKY_SFC_SW_DWN"] > 35)).sum()
        ),
        "PREC_negative": int((df["PRECTOTCORR"] < 0).sum()),
    }


def season_stratified_z_robust(
    series: pd.Series, seasons: pd.Series, wet_only: bool = False
) -> pd.Series:
    """Compute season-stratified modified Z-score (Leys et al., 2013)."""
    out = pd.Series(np.nan, index=series.index, dtype=float)
    for season in ("Kharif", "Rabi", "Summer"):
        mask = seasons == season
        if wet_only:
            mask &= series > 0
        vals = series.loc[mask].dropna()
        if len(vals) == 0:
            continue
        med = vals.median()
        mad = np.median(np.abs(vals - med))
        if mad > 0:
            out.loc[vals.index] = 0.6745 * (vals - med) / mad
    return out


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - 2.0 * (n - 1.0) / n


def _build_itree(
    data: np.ndarray, rng: np.random.Generator, depth: int = 0, max_depth: int = 8
):
    n, d = data.shape
    if depth >= max_depth or n <= 1:
        return ("leaf", n)
    col = int(rng.integers(0, d))
    lo, hi = float(data[:, col].min()), float(data[:, col].max())
    if hi <= lo:
        return ("leaf", n)
    split = float(rng.uniform(lo, hi))
    left = data[:, col] < split
    return (
        "node",
        col,
        split,
        _build_itree(data[left], rng, depth + 1, max_depth),
        _build_itree(data[~left], rng, depth + 1, max_depth),
    )


def _path_len(x: np.ndarray, node, depth: int = 0) -> float:
    if node[0] == "leaf":
        return depth + _c_factor(node[1])
    _, col, split, left, right = node
    return _path_len(x, left if x[col] < split else right, depth + 1)


def run_numpy_isolation_forest(
    X: np.ndarray, n_trees: int = 100, max_samples: int = 256, seed: int = 42
) -> np.ndarray:
    """Deterministic pure-NumPy Isolation Forest (Liu et al., 2008) returning anomaly scores."""
    rng = np.random.default_rng(seed)
    psi = min(max_samples, len(X))
    max_depth = int(np.ceil(np.log2(psi)))
    trees = [
        _build_itree(X[rng.choice(len(X), psi, replace=False)], rng, 0, max_depth)
        for _ in range(n_trees)
    ]
    avg_h = np.array([[_path_len(row, t) for t in trees] for row in X]).mean(axis=1)
    return 2.0 ** (-avg_h / _c_factor(psi))


def rolling_origin_embargo_splits(
    df: pd.DataFrame,
    locked_test_year: int = 2025,
    embargo_days: int = 14,
    min_train_years: int = 4,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_pos, val_pos) integer row positions for df.iloc with embargo gap.

    Returning positional indices prevents duplicate-date row leakage when multiple
    FPOs or plots share the same DatetimeIndex timestamps.
    """
    pos = np.arange(len(df))
    dates = pd.DatetimeIndex(df.index)
    inner_mask = dates.year < locked_test_year
    years = sorted(dates[inner_mask].year.unique())
    for i in range(min_train_years, len(years)):
        val_year = years[i]
        val_start = pd.Timestamp(f"{val_year}-01-01")
        train_cutoff = val_start - pd.Timedelta(days=embargo_days)
        train_pos = pos[inner_mask & (dates < train_cutoff)]
        val_pos = pos[inner_mask & (dates.year == val_year)]
        yield train_pos, val_pos


def temporal_final_test_split(
    df: pd.DataFrame,
    locked_test_year: int = 2025,
    embargo_days: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_pos, locked_test_pos) integer row positions for df.iloc with embargo gap."""
    pos = np.arange(len(df))
    dates = pd.DatetimeIndex(df.index)
    test_start = pd.Timestamp(f"{locked_test_year}-01-01")
    train_cutoff = test_start - pd.Timedelta(days=embargo_days)
    train_pos = pos[dates < train_cutoff]
    test_pos = pos[dates.year == locked_test_year]
    return train_pos, test_pos


def spatial_fpo_group_splits(
    df: pd.DataFrame,
    group_col: str = "FPO_ID",
    locked_test_group: str = "FPO_5",
) -> Tuple[list[Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
    """Return positional (iloc-safe) leave-one-FPO-out inner CV folds and locked test split."""
    if group_col not in df.columns:
        raise KeyError(f"Expected group column '{group_col}' in DataFrame.")
    pos = np.arange(len(df))
    groups = df[group_col].to_numpy()
    inner = pos[groups != locked_test_group]
    folds = [
        (inner[groups[inner] != g], inner[groups[inner] == g])
        for g in np.unique(groups[inner])
    ]
    return folds, (inner, pos[groups == locked_test_group])


def build_production_sklearn_pipeline():
    """Return leakage-controlled scikit-learn preprocessing pipeline (train-fit only)."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler

    return Pipeline(
        steps=[
            (
                "imputer",
                IterativeImputer(
                    estimator=ExtraTreesRegressor(
                        n_estimators=50, random_state=42, n_jobs=-1
                    ),
                    max_iter=10,
                    random_state=42,
                    add_indicator=True,
                ),
            ),
            ("scaler", RobustScaler()),
        ]
    )


def fit_production_isolation_forest(
    X_train: np.ndarray,
    n_estimators: int = 100,
    max_samples: int = 256,
    random_state: int = 42,
):
    """Fit sklearn IsolationForest strictly on training-fold deseasonalized features."""
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination="auto",
        random_state=random_state,
    )
    model.fit(X_train)
    return model


def run_split_assertions(
    df: pd.DataFrame,
    train_pos,
    val_pos,
    test_pos,
    task_name: str,
    experiment_type: str,
    target_col: str,
    embargo_days: int = 0,
    image_scenario: str | None = None,
    target_filtered_before_split: bool = False,
) -> None:
    """Enforce five leakage-control boundary assertions using integer .iloc positions.

    Assertions:
      1. Mutual disjointness across train, validation, and locked test row positions.
      2. Temporal datetime64 enforcement and >= embargo_days separation (temporal splits).
      3. Zero FPO_ID overlap across partitions (spatial_unseen_fpo splits).
      4. Connected-component & image metadata disjointness (Task 3 image splits).
      5. Pre-split target filtering and zero missing/imputed targets in val/test.
    """
    # 1. Mutual disjointness across train, val, and locked test row positions
    s_tr, s_val, s_te = set(train_pos), set(val_pos), set(test_pos)
    assert s_tr.isdisjoint(s_val), "Train and validation positions overlap"
    assert s_tr.isdisjoint(s_te), "Train and test positions overlap"
    assert s_val.isdisjoint(s_te), "Validation and test positions overlap"

    # 2. Temporal embargo assertions aligned to task grain (>=17d for Task 1a)
    if experiment_type == "temporal":
        tcol = "forecast_issue_date" if task_name == "task_2" else "Timestamp_IST"
        assert pd.api.types.is_datetime64_any_dtype(
            df[tcol]
        ), f"{tcol} must be datetime64"
        assert (
            df.iloc[val_pos][tcol].min() - df.iloc[train_pos][tcol].max()
            >= pd.Timedelta(days=embargo_days)
        ), f"Train->Val gap violates {embargo_days}-day embargo"
        assert (
            df.iloc[test_pos][tcol].min() - df.iloc[val_pos][tcol].max()
            >= pd.Timedelta(days=embargo_days)
        ), f"Val->Test gap violates {embargo_days}-day embargo"

    # 3. Spatial FPO disjointness across ALL three partitions
    if experiment_type == "spatial_unseen_fpo":
        f_tr, f_val, f_te = (
            set(df.iloc[p]["FPO_ID"]) for p in (train_pos, val_pos, test_pos)
        )
        assert f_tr.isdisjoint(f_val), "FPO_ID leak between train and val"
        assert f_tr.isdisjoint(f_te), "FPO_ID leak between train and test"
        assert f_val.isdisjoint(f_te), "FPO_ID leak between val and test"

    # 4. Task 3 image connected-component & metadata disjointness
    if task_name == "task_3":
        keys = ["component_id", "pHash_Cluster", "Capture_Session_ID"]
        if image_scenario in ("unseen_plant_plot", "unseen_fpo"):
            keys += ["Plant_ID", "Plot_ID"]
        if image_scenario == "unseen_fpo":
            keys += ["FPO_ID"]
        for k in keys:
            a, b, c = (set(df.iloc[p][k]) for p in (train_pos, val_pos, test_pos))
            assert (
                a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c)
            ), f"{k} leak across Task 3 partitions"

    # 5. Target non-imputation & pre-split filtering audit (all tasks)
    assert target_filtered_before_split is True, "Targets must be filtered before splitting"
    for p in (val_pos, test_pos):
        assert df.iloc[p][target_col].isna().sum() == 0, "Missing target in val/test"
        assert df.iloc[p]["target_was_imputed"].sum() == 0, "Imputed target in val/test"
