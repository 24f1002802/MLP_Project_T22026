"""Export trained LightGBM/XGBoost models and exact preprocessing artifacts from Kaggle.

Two ways to run on Kaggle:
1. Fast standalone (~2-5 min, NO 10-hour RandomizedSearchCV):
   Uses the already-tuned best hyperparameters from Cells 69 & 72 of
   `24f1002802-notebook-2026t2.ipynb`:
       from export_artifacts import quick_train_and_export
       quick_train_and_export(
           raw_train_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv",
           raw_test_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv",
           output_dir="/kaggle/working/deployment_artifacts",
       )

2. Export already-trained models in memory:
       from export_artifacts import export_deployment_artifacts
       export_deployment_artifacts(
           raw_train_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv",
           raw_test_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv",
           best_lgbm=best_lgbm,
           best_xgb=best_xgb,
           output_dir="/kaggle/working/deployment_artifacts",
       )
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

try:
    from preprocessing import (
        DROP_MISSING_COLS,
        FREQ_COLS,
        TARGET_ENCODE_COLS,
        engineer_domain_features,
    )
except ModuleNotFoundError:
    # Support Kaggle Dataset uploads under /kaggle/input/*/preprocessing.py
    kaggle_input = pathlib.Path("/kaggle/input")
    if kaggle_input.exists():
        for match in kaggle_input.rglob("preprocessing.py"):
            sys.path.insert(0, str(match.parent))
            break
    try:
        from preprocessing import (
            DROP_MISSING_COLS,
            FREQ_COLS,
            TARGET_ENCODE_COLS,
            engineer_domain_features,
        )
    except ModuleNotFoundError as exc:
        # Support pasting preprocessing.py into an earlier Kaggle notebook cell
        if not all(
            name in globals()
            for name in (
                "DROP_MISSING_COLS",
                "FREQ_COLS",
                "TARGET_ENCODE_COLS",
                "engineer_domain_features",
            )
        ):
            raise ModuleNotFoundError(
                "Could not find `preprocessing.py`. Either upload `preprocessing.py` alongside "
                "`export_artifacts.py`, or paste the contents of `preprocessing.py` into a cell "
                "above and run it first."
            ) from exc


BEST_XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
    "subsample": 0.8,
    "reg_lambda": 2,
    "reg_alpha": 0.1,
    "n_estimators": 3000,
    "min_child_weight": 7,
    "max_depth": 12,
    "learning_rate": 0.01,
    "gamma": 0,
    "colsample_bytree": 0.8,
}

BEST_LGBM_PARAMS: dict[str, Any] = {
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
    "subsample": 0.8,
    "num_leaves": 511,
    "n_estimators": 3000,
    "min_child_samples": 20,
    "learning_rate": 0.02,
    "colsample_bytree": 0.7,
}


def _build_training_matrices(
    raw_train_path: str,
    raw_test_path: str,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Build the 106-feature training matrix, log1p target, and preprocessing artifacts."""
    train_raw = pd.read_csv(raw_train_path, low_memory=False)
    test_raw = pd.read_csv(raw_test_path, low_memory=False)

    # 1. Exact median manufacture year (after replacing 1001 -> NaN)
    train_years = pd.to_numeric(train_raw["ManufactureYear"], errors="coerce").replace(1001, np.nan)
    median_year = float(train_years.median())

    # 2. Clean & engineer domain features
    train_df = engineer_domain_features(train_raw, median_year=median_year)
    test_df = engineer_domain_features(test_raw, median_year=median_year)

    # 3. Drop >90% missing columns determined on train
    missing_pct = train_df.isnull().mean() * 100
    drop_cols = [c for c in missing_pct[missing_pct > 90].index.tolist() if c != "TargetValue"]
    if not drop_cols:
        drop_cols = list(DROP_MISSING_COLS)
    train_df.drop(columns=drop_cols, inplace=True, errors="ignore")
    test_df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # 4. Frequency encoding maps
    freq_maps: dict[str, dict[Any, int]] = {}
    for col in FREQ_COLS:
        if col in train_df.columns:
            fmap = train_df[col].value_counts().to_dict()
            freq_maps[col] = fmap
            train_df[f"{col}_FREQ"] = train_df[col].map(fmap)
            test_df[f"{col}_FREQ"] = test_df[col].map(fmap).fillna(0)

    # 5. 5-Fold OOF Target Encoding on train + full group means for inference
    global_target_mean = float(train_df["TargetValue"].mean())
    te_maps: dict[str, dict[Any, float]] = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for col in TARGET_ENCODE_COLS:
        if col in train_df.columns:
            oof_te = pd.Series(index=train_df.index, dtype=float)
            for tr_idx, val_idx in kf.split(train_df):
                fold_means = train_df.iloc[tr_idx].groupby(col)["TargetValue"].mean()
                oof_te.iloc[val_idx] = train_df.iloc[val_idx][col].map(fold_means)
            train_df[f"{col}_TE"] = oof_te.fillna(global_target_mean)

            full_tmap = train_df.groupby(col)["TargetValue"].mean().to_dict()
            te_maps[col] = full_tmap
            test_df[f"{col}_TE"] = test_df[col].map(full_tmap).fillna(global_target_mean)

    train_df.drop(columns=TARGET_ENCODE_COLS, inplace=True, errors="ignore")
    test_df.drop(columns=TARGET_ENCODE_COLS, inplace=True, errors="ignore")

    y = np.log1p(train_df["TargetValue"])
    X = train_df.drop(columns=["TargetValue"])

    # 6. Missing indicator columns
    miss_cols: list[str] = []
    for col in list(X.columns):
        if X[col].isnull().sum() > 0:
            miss_cols.append(col)
            X[f"{col}_MISS"] = X[col].isnull().astype(int)
            test_df[f"{col}_MISS"] = test_df[col].isnull().astype(int)

    # 7. Numerical medians
    num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
    num_medians: dict[str, float] = {}
    for col in num_cols:
        med = float(X[col].median())
        num_medians[col] = med
        X[col] = X[col].fillna(med)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(med)

    # 8. Categorical label encodings & UI dropdown choices
    cat_cols = X.select_dtypes(include="object").columns
    le_mappings: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        X[col] = X[col].fillna("Missing").astype(str)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna("Missing").astype(str)
            combined = pd.concat([X[col], test_df[col]], axis=0)
        else:
            combined = X[col]
        le = LabelEncoder()
        le.fit(combined)
        X[col] = le.transform(X[col])
        le_mappings[col] = {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}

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
        "median_year": median_year,
        "drop_cols": drop_cols,
        "freq_maps": freq_maps,
        "te_maps": te_maps,
        "global_target_mean": global_target_mean,
        "miss_cols": miss_cols,
        "num_medians": num_medians,
        "le_mappings": le_mappings,
        "feature_columns": list(X.columns),
        "ui_choices": ui_choices,
    }
    return X, y, artifacts


def _save_bundle(
    out_path: pathlib.Path,
    artifacts: dict[str, Any],
    best_lgbm: Any,
    best_xgb: Any | None,
) -> pathlib.Path:
    """Write compressed joblib artifacts and print resulting file sizes."""
    out_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, out_path / "preprocessing_artifacts.joblib", compress=3)
    joblib.dump(best_lgbm, out_path / "best_lgbm.joblib", compress=3)
    files = ["preprocessing_artifacts.joblib", "best_lgbm.joblib"]

    if best_xgb is not None:
        joblib.dump(best_xgb, out_path / "best_xgb.joblib", compress=3)
        files.append("best_xgb.joblib")

    for fname in files:
        size_mb = (out_path / fname).stat().st_size / (1024 * 1024)
        print(f"Saved {fname}: {size_mb:.2f} MB")
    return out_path


def export_deployment_artifacts(
    raw_train_path: str,
    raw_test_path: str,
    best_lgbm: Any,
    best_xgb: Any | None = None,
    output_dir: str = "artifacts",
) -> pathlib.Path:
    """Export already-trained models alongside deterministic preprocessing maps."""
    _, _, artifacts = _build_training_matrices(raw_train_path, raw_test_path)
    return _save_bundle(pathlib.Path(output_dir), artifacts, best_lgbm, best_xgb)


def quick_train_and_export(
    raw_train_path: str,
    raw_test_path: str,
    output_dir: str = "artifacts",
    train_xgb: bool = True,
    use_gpu_for_xgb: bool = False,
) -> pathlib.Path:
    """Fit best LightGBM and XGBoost once using tuned hyperparameters (skips RandomizedSearchCV)."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    X, y, artifacts = _build_training_matrices(raw_train_path, raw_test_path)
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

    return _save_bundle(pathlib.Path(output_dir), artifacts, best_lgbm, best_xgb)
