"""Export trained LightGBM/XGBoost/CatBoost models and preprocessing artifacts.

Mirrors the exact pipeline from ``24f1002802-notebook-2026t2(updated).ipynb``:
- Drops ``TransactionID`` and >90% missing columns
- Pre-imputation ``ManufactureYear_IS_1001``, ``OperationalHoursMeter_IS_ZERO``, and ``_MISS`` flags
- Temporal features + ``DaysSinceStart``, 99.5th-percentile hours clipping, ``Spec_BaseClass`` group medians
- Relative group features (``Age_Diff_From_Base``, ``Hours_Ratio_To_Base``)
- Frequency encoding + leak-free train-only integer category mapping
- Smoothed Bayesian log-target encoding (``smooth=10``) with 5-fold OOF on train
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

try:
    from preprocessing import (
        DROP_MISSING_COLS,
        FREQ_COLS,
        TARGET_ENCODE_COLS,
        add_temporal_and_domain_features,
        prepare_base_features,
    )
except ModuleNotFoundError:
    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("preprocessing.py"):
            sys.path.insert(0, str(match.parent))
            break
    from preprocessing import (
        DROP_MISSING_COLS,
        FREQ_COLS,
        TARGET_ENCODE_COLS,
        add_temporal_and_domain_features,
        prepare_base_features,
    )


BEST_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 1500,
    "learning_rate": 0.025,
    "num_leaves": 255,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

BEST_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 1500,
    "learning_rate": 0.025,
    "max_depth": 10,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "tree_method": "hist",
    "eval_metric": "rmse",
    "random_state": 42,
    "n_jobs": -1,
}

BEST_CAT_PARAMS: dict[str, Any] = {
    "iterations": 2000,
    "learning_rate": 0.04,
    "depth": 8,
    "loss_function": "RMSE",
    "random_seed": 42,
    "verbose": False,
}


def _build_training_matrices(
    raw_train_path: str,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Build the 124-feature training matrix, log1p target, and preprocessing artifacts."""
    train_raw = pd.read_csv(raw_train_path, low_memory=False)
    y = np.log1p(train_raw["TargetValue"].values)

    # 1. Determine >90% missing columns on raw train
    missing_pct = train_raw.drop(columns=["TargetValue", "TransactionID"], errors="ignore").isnull().mean() * 100
    drop_cols = missing_pct[missing_pct > 90].index.tolist()
    if not drop_cols:
        drop_cols = list(DROP_MISSING_COLS)

    # 2. Base cleaning & sentinel flags
    train_df = prepare_base_features(train_raw, drop_cols=drop_cols)

    # 3. Missingness indicator columns before imputation
    miss_cols = [col for col in train_df.columns if train_df[col].isnull().sum() > 0]
    for col in miss_cols:
        train_df[f"{col}_MISS"] = train_df[col].isnull().astype(int)

    # 4. Temporal stats, hours clipping & Spec_BaseClass group medians
    train_dates = pd.to_datetime(train_df["TransactionDate"], errors="coerce")
    min_date = train_dates.min()
    hours_cap = float(train_df["OperationalHoursMeter"].quantile(0.995))

    # Compute group medians on clipped hours and valid years
    tmp_hours = train_df["OperationalHoursMeter"].clip(lower=0, upper=hours_cap)
    tmp_years = train_df["ManufactureYear"]
    group_medians: dict[str, dict[Any, float]] = {
        "ManufactureYear": tmp_years.groupby(train_df["Spec_BaseClass"]).median().dropna().to_dict(),
        "OperationalHoursMeter": tmp_hours.groupby(train_df["Spec_BaseClass"]).median().dropna().to_dict(),
    }
    global_medians: dict[str, float] = {
        "ManufactureYear": float(tmp_years.median()),
        "OperationalHoursMeter": float(tmp_hours.median()),
    }

    # Temporary pass to compute MachineAge & OperationalHoursMeter for base-class relative medians
    tmp_years_filled = tmp_years.fillna(train_df["Spec_BaseClass"].map(group_medians["ManufactureYear"])).fillna(
        global_medians["ManufactureYear"]
    )
    tmp_hours_filled = tmp_hours.fillna(train_df["Spec_BaseClass"].map(group_medians["OperationalHoursMeter"])).fillna(
        global_medians["OperationalHoursMeter"]
    )
    tmp_age = (train_dates.dt.year - tmp_years_filled).clip(0, 60)

    base_age_med = tmp_age.groupby(train_df["Spec_BaseClass"]).median().dropna().to_dict()
    global_age_med = float(tmp_age.median())
    base_hrs_med = tmp_hours_filled.groupby(train_df["Spec_BaseClass"]).median().dropna().to_dict()
    global_hrs_med = float(tmp_hours_filled.median())

    train_df = add_temporal_and_domain_features(
        train_df,
        min_date=min_date,
        hours_cap=hours_cap,
        group_medians=group_medians,
        global_medians=global_medians,
        base_age_med=base_age_med,
        global_age_med=global_age_med,
        base_hrs_med=base_hrs_med,
        global_hrs_med=global_hrs_med,
    )

    # 5. Frequency encoding maps
    freq_maps: dict[str, dict[Any, int]] = {}
    for col in FREQ_COLS:
        if col in train_df.columns:
            fmap = train_df[col].value_counts().to_dict()
            freq_maps[col] = fmap
            train_df[f"{col}_FREQ"] = train_df[col].map(fmap).fillna(0)

    # 6. Leak-free train-only integer category mapping
    cat_cols = train_df.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_mappings: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        train_df[col] = train_df[col].fillna("Missing").astype(str)
        unique_vals = train_df[col].unique()
        mapping = {str(val): int(idx) for idx, val in enumerate(unique_vals)}
        cat_mappings[col] = mapping
        train_df[col] = train_df[col].map(mapping).fillna(-1).astype(int)

    # 7. Smoothed Bayesian log-target encoding (5-fold OOF for train, full smoothed map for inference)
    smooth = 10.0
    global_target_mean = float(np.mean(y))
    te_cols = [col for col in TARGET_ENCODE_COLS if col in train_df.columns]
    te_maps: dict[str, dict[Any, float]] = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_series = pd.Series(y, index=train_df.index)

    for col in te_cols:
        oof_te = pd.Series(global_target_mean, index=train_df.index, dtype=float)
        for tr_idx, va_idx in kf.split(train_df):
            sub_x = train_df.iloc[tr_idx][col]
            sub_y = y_series.iloc[tr_idx]
            stats_df = pd.DataFrame({"col": sub_x, "y": sub_y}).groupby("col")["y"].agg(["count", "mean"])
            smoothed = (stats_df["count"] * stats_df["mean"] + smooth * global_target_mean) / (
                stats_df["count"] + smooth
            )
            oof_te.iloc[va_idx] = train_df.iloc[va_idx][col].map(smoothed).fillna(global_target_mean)

        train_df[f"{col}_TE"] = oof_te.values

        full_stats = pd.DataFrame({"col": train_df[col], "y": y_series}).groupby("col")["y"].agg(["count", "mean"])
        full_smoothed = (full_stats["count"] * full_stats["mean"] + smooth * global_target_mean) / (
            full_stats["count"] + smooth
        )
        te_maps[col] = full_smoothed.to_dict()

    # 8. UI dropdown choices from raw training data
    ui_choices: dict[str, list[Any]] = {}
    for col in [
        "Spec_BaseClass",
        "Spec_SubClass",
        "RegionCode",
        "VendorPartnerID",
        "FunctionalClassification",
        "InventoryGroupCategory",
        "InventoryGroupDescription",
        "CabinType",
        "DrivetrainType",
        "UtilizationTier",
        "DataOriginCode",
        "Forks",
        "AssetScaleFactor",
    ]:
        if col in train_raw.columns:
            ui_choices[col] = train_raw[col].dropna().astype(str).value_counts().head(50).index.tolist()

    ui_choices["ProductConfigID"] = (
        train_raw["ProductConfigID"].dropna().astype(int).value_counts().head(50).index.tolist()
    )

    artifacts = {
        "drop_cols": drop_cols,
        "miss_cols": miss_cols,
        "min_date": min_date.isoformat(),
        "hours_cap": hours_cap,
        "group_medians": group_medians,
        "global_medians": global_medians,
        "base_age_med": base_age_med,
        "global_age_med": global_age_med,
        "base_hrs_med": base_hrs_med,
        "global_hrs_med": global_hrs_med,
        "freq_maps": freq_maps,
        "cat_mappings": cat_mappings,
        "te_maps": te_maps,
        "global_target_mean": global_target_mean,
        "feature_columns": list(train_df.columns),
        "ui_choices": ui_choices,
    }
    return train_df, y, artifacts


def _save_bundle(
    out_path: pathlib.Path,
    artifacts: dict[str, Any],
    best_lgbm: Any,
    best_xgb: Any | None,
    best_cat: Any | None = None,
) -> pathlib.Path:
    """Write compressed joblib artifacts and print resulting file sizes."""
    out_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, out_path / "preprocessing_artifacts.joblib", compress=3)
    joblib.dump(best_lgbm, out_path / "best_lgbm.joblib", compress=3)
    files = ["preprocessing_artifacts.joblib", "best_lgbm.joblib"]

    if best_xgb is not None:
        joblib.dump(best_xgb, out_path / "best_xgb.joblib", compress=3)
        files.append("best_xgb.joblib")

    if best_cat is not None:
        joblib.dump(best_cat, out_path / "best_cat.joblib", compress=3)
        files.append("best_cat.joblib")

    for fname in files:
        size_mb = (out_path / fname).stat().st_size / (1024 * 1024)
        print(f"Saved {fname}: {size_mb:.2f} MB")
    return out_path


def quick_train_and_export(
    raw_train_path: str,
    output_dir: str = "artifacts",
    train_xgb: bool = True,
    train_cat: bool = True,
    use_gpu_for_xgb: bool = False,
) -> pathlib.Path:
    """Fit LightGBM, XGBoost, and CatBoost using tuned hyperparameters from the updated notebook."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    X, y, artifacts = _build_training_matrices(raw_train_path)
    print(f"Training matrix ready: {X.shape}")

    best_lgbm = LGBMRegressor(**BEST_LGBM_PARAMS)
    best_lgbm.fit(X, y)
    print("LightGBM fit complete.")

    best_xgb = None
    if train_xgb:
        xgb_cfg = dict(BEST_XGB_PARAMS)
        if use_gpu_for_xgb:
            xgb_cfg["device"] = "cuda"
        best_xgb = XGBRegressor(**xgb_cfg)
        best_xgb.fit(X, y)
        print("XGBoost fit complete.")

    best_cat = None
    if train_cat:
        try:
            from catboost import CatBoostRegressor

            best_cat = CatBoostRegressor(**BEST_CAT_PARAMS)
            best_cat.fit(X, y)
            print("CatBoost fit complete.")
        except ImportError:
            print("CatBoost not installed; skipping CatBoost fit.")

    return _save_bundle(pathlib.Path(output_dir), artifacts, best_lgbm, best_xgb, best_cat)


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    quick_train_and_export(
        raw_train_path=str(root / "data" / "train.csv"),
        output_dir=str(pathlib.Path(__file__).resolve().parent / "artifacts"),
    )
