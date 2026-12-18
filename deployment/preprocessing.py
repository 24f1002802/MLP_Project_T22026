"""Shared preprocessing and inference pipeline for Heavy Equipment Selling Price Prediction.

Mirrors the exact data cleaning, outlier clipping, group-median imputation,
relative group features, frequency encoding, leak-free category mapping,
and smoothed log-target encoding from ``24f1002802-notebook-2026t2(updated).ipynb``.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

DROP_MISSING_COLS: list[str] = ["col4", "col5", "col18", "col19"]

FREQ_COLS: list[str] = [
    "ProductConfigID",
    "Spec_FullDescriptor",
    "Spec_BaseClass",
    "Spec_SubClass",
    "InventoryGroupDescription",
    "RegionCode",
    "FunctionalClassification",
    "InventoryGroupCategory",
    "CabinType",
    "DrivetrainType",
    "UtilizationTier",
    "DataOriginCode",
]

TARGET_ENCODE_COLS: list[str] = [
    "AssetID",
    "VendorPartnerID",
    "ProductConfigID",
    "Spec_FullDescriptor",
    "Spec_BaseClass",
    "Spec_SubClass",
    "Spec_ReleaseSeries",
    "Spec_VariantModifier",
    "RegionCode",
    "InventoryGroupCategory",
    "InventoryGroupDescription",
    "FunctionalClassification",
    "CabinType",
    "DrivetrainType",
    "UtilizationTier",
    "DataOriginCode",
    "Forks",
]

REQUIRED_RAW_DEFAULTS: dict[str, Any] = {
    "AssetID": 0,
    "ProductConfigID": 0,
    "DataOriginCode": "Missing",
    "VendorPartnerID": "Missing",
    "ManufactureYear": np.nan,
    "OperationalHoursMeter": np.nan,
    "UtilizationTier": np.nan,
    "TransactionDate": "2012-01-01",
    "Spec_FullDescriptor": "Missing",
    "Spec_BaseClass": "Missing",
    "Spec_SubClass": np.nan,
    "Spec_ReleaseSeries": np.nan,
    "Spec_VariantModifier": np.nan,
    "AssetScaleFactor": np.nan,
    "FunctionalClassification": "Missing",
    "RegionCode": "Missing",
    "InventoryGroupCategory": "Missing",
    "InventoryGroupDescription": "Missing",
    "CabinType": "Missing",
    "Forks": np.nan,
    "DrivetrainType": np.nan,
    "col1": np.nan,
    "col3": np.nan,
    "col6": np.nan,
    "col7": np.nan,
    "col8": np.nan,
    "col9": np.nan,
    "col10": np.nan,
    "col11": np.nan,
    "col12": np.nan,
    "col13": np.nan,
    "col14": np.nan,
    "col15": np.nan,
    "col16": np.nan,
    "col20": np.nan,
    "col21": np.nan,
    "col22": np.nan,
    "col23": np.nan,
    "col24": np.nan,
    "col25": np.nan,
    "col27": np.nan,
    "col28": np.nan,
    "col29": np.nan,
    "col30": np.nan,
}


def prepare_base_features(
    raw_df: pd.DataFrame,
    drop_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Drop target/ID columns, >90% missing columns, and create pre-imputation sentinel flags."""
    out = raw_df.copy()
    out = out.drop(columns=["TargetValue", "TransactionID"], errors="ignore")

    for col, default_val in REQUIRED_RAW_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default_val

    cols_to_drop = drop_cols if drop_cols is not None else DROP_MISSING_COLS
    out = out.drop(columns=cols_to_drop, errors="ignore")

    out["ManufactureYear"] = pd.to_numeric(out["ManufactureYear"], errors="coerce")
    out["ManufactureYear_IS_1001"] = (out["ManufactureYear"] == 1001).astype(int)
    out["ManufactureYear"] = out["ManufactureYear"].replace(1001, np.nan)

    out["OperationalHoursMeter"] = pd.to_numeric(out["OperationalHoursMeter"], errors="coerce")
    out["OperationalHoursMeter_IS_ZERO"] = (out["OperationalHoursMeter"] == 0).astype(int)
    return out


def add_temporal_and_domain_features(
    df: pd.DataFrame,
    min_date: pd.Timestamp,
    hours_cap: float,
    group_medians: dict[str, dict[Any, float]],
    global_medians: dict[str, float],
    base_age_med: dict[Any, float],
    global_age_med: float,
    base_hrs_med: dict[Any, float],
    global_hrs_med: float,
) -> pd.DataFrame:
    """Extract temporal features, clip hours, impute by Spec_BaseClass, and compute domain features."""
    out = df.copy()

    out["TransactionDate"] = pd.to_datetime(out["TransactionDate"], errors="coerce")
    if out["TransactionDate"].isna().any():
        out["TransactionDate"] = out["TransactionDate"].fillna(min_date)

    out["SaleYear"] = out["TransactionDate"].dt.year
    out["SaleMonth"] = out["TransactionDate"].dt.month
    out["SaleQuarter"] = out["TransactionDate"].dt.quarter
    out["SaleDayOfWeek"] = out["TransactionDate"].dt.day_of_week
    out["SaleDayOfYear"] = out["TransactionDate"].dt.day_of_year
    out["SaleMonthSin"] = np.sin(2 * np.pi * out["SaleMonth"] / 12)
    out["SaleMonthCos"] = np.cos(2 * np.pi * out["SaleMonth"] / 12)
    out["DaysSinceStart"] = (out["TransactionDate"] - min_date).dt.days
    out = out.drop(columns=["TransactionDate"], errors="ignore")

    out["OperationalHoursMeter"] = out["OperationalHoursMeter"].clip(lower=0, upper=hours_cap)

    for col in ("ManufactureYear", "OperationalHoursMeter"):
        gmap = group_medians.get(col, {})
        gmed = float(global_medians[col])
        out[col] = out[col].fillna(out["Spec_BaseClass"].map(gmap)).fillna(gmed)

    out["MachineAge"] = (out["SaleYear"] - out["ManufactureYear"]).clip(0, 60)
    out["AgeLog"] = np.log1p(out["MachineAge"])
    out["IsOldMachine"] = (out["MachineAge"] >= 20).astype(int)
    out["HoursLog"] = np.log1p(out["OperationalHoursMeter"].clip(lower=0))
    out["HoursPerYear"] = out["OperationalHoursMeter"] / (out["MachineAge"] + 1)
    out["AgeHoursLog"] = np.log1p((out["MachineAge"] * out["OperationalHoursMeter"]).clip(lower=0))

    out["BaseClass_Median_Age"] = out["Spec_BaseClass"].map(base_age_med).fillna(global_age_med)
    out["Age_Diff_From_Base"] = out["MachineAge"] - out["BaseClass_Median_Age"]
    out["BaseClass_Median_Hours"] = out["Spec_BaseClass"].map(base_hrs_med).fillna(global_hrs_med)
    out["Hours_Ratio_To_Base"] = out["OperationalHoursMeter"] / (out["BaseClass_Median_Hours"] + 1)
    return out


def transform_for_inference(raw_df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    """Transform raw input rows into the exact 124-feature numeric matrix expected by models."""
    drop_cols: list[str] = artifacts.get("drop_cols", DROP_MISSING_COLS)
    miss_cols: list[str] = artifacts["miss_cols"]
    min_date = pd.Timestamp(artifacts["min_date"])
    hours_cap = float(artifacts["hours_cap"])
    group_medians: dict[str, dict[Any, float]] = artifacts["group_medians"]
    global_medians: dict[str, float] = artifacts["global_medians"]
    base_age_med: dict[Any, float] = artifacts["base_age_med"]
    global_age_med = float(artifacts["global_age_med"])
    base_hrs_med: dict[Any, float] = artifacts["base_hrs_med"]
    global_hrs_med = float(artifacts["global_hrs_med"])
    freq_maps: dict[str, dict[Any, int]] = artifacts["freq_maps"]
    cat_mappings: dict[str, dict[str, int]] = artifacts["cat_mappings"]
    te_maps: dict[str, dict[Any, float]] = artifacts["te_maps"]
    global_target_mean = float(artifacts["global_target_mean"])
    feature_columns: list[str] = artifacts["feature_columns"]

    df = prepare_base_features(raw_df, drop_cols=drop_cols)

    # Create _MISS flags before imputation (matching training notebook Cell 48)
    for col in miss_cols:
        if col in df.columns:
            df[f"{col}_MISS"] = df[col].isnull().astype(int)
        else:
            df[f"{col}_MISS"] = 1

    df = add_temporal_and_domain_features(
        df,
        min_date=min_date,
        hours_cap=hours_cap,
        group_medians=group_medians,
        global_medians=global_medians,
        base_age_med=base_age_med,
        global_age_med=global_age_med,
        base_hrs_med=base_hrs_med,
        global_hrs_med=global_hrs_med,
    )

    for col in FREQ_COLS:
        if col in df.columns and col in freq_maps:
            df[f"{col}_FREQ"] = df[col].map(freq_maps[col]).fillna(0)

    for col, mapping in cat_mappings.items():
        if col in df.columns:
            series = df[col].fillna("Missing").astype(str)
            df[col] = series.map(mapping).fillna(-1).astype(int)

    for col in TARGET_ENCODE_COLS:
        if col in df.columns and col in te_maps:
            df[f"{col}_TE"] = df[col].map(te_maps[col]).fillna(global_target_mean)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    return df[feature_columns]


def predict_prices(
    raw_df: pd.DataFrame,
    artifacts: dict[str, Any],
    lgbm_model: Any | None = None,
    xgb_model: Any | None = None,
    cat_model: Any | None = None,
    lgb_weight: float = 0.35,
    xgb_weight: float = 0.45,
    cat_weight: float = 0.20,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Run log-space inference and invert via expm1 (clipped >= 0) to return selling prices."""
    features = transform_for_inference(raw_df, artifacts)

    lgb_log = lgbm_model.predict(features) if lgbm_model is not None else None
    xgb_log = xgb_model.predict(features) if xgb_model is not None else None
    cat_log = cat_model.predict(features) if cat_model is not None else None

    weighted_sum = None
    total_w = 0.0
    for pred, weight in (
        (lgb_log, lgb_weight),
        (xgb_log, xgb_weight),
        (cat_log, cat_weight),
    ):
        if pred is not None and weight > 0:
            weighted_sum = pred * weight if weighted_sum is None else (weighted_sum + pred * weight)
            total_w += weight

    if weighted_sum is None or total_w <= 0:
        raise ValueError("At least one trained model (LightGBM, XGBoost, or CatBoost) must be loaded.")

    pred_log = weighted_sum / total_w
    final_price = np.clip(np.expm1(pred_log), 0.0, None)
    lgb_price = np.clip(np.expm1(lgb_log), 0.0, None) if lgb_log is not None else None
    xgb_price = np.clip(np.expm1(xgb_log), 0.0, None) if xgb_log is not None else None
    cat_price = np.clip(np.expm1(cat_log), 0.0, None) if cat_log is not None else None
    return final_price, lgb_price, xgb_price, cat_price
