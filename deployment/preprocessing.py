"""Shared preprocessing and inference pipeline for Heavy Equipment Selling Price Prediction.

Mirrors the exact data cleaning, feature engineering, frequency encoding,
target encoding, missingness indicator generation, imputation, and label
encoding steps from ``notebook/24f1002802-notebook-2026t2.ipynb``.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

DROP_MISSING_COLS: list[str] = ["col4", "col5", "col18", "col19"]

FREQ_COLS: list[str] = [
    "ProductConfigID",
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
    "TransactionID": 0,
    "AssetID": 0,
    "ProductConfigID": 0,
    "DataOriginCode": "Missing",
    "VendorPartnerID": "Missing",
    "ManufactureYear": 1998,
    "OperationalHoursMeter": 0.0,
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


def engineer_domain_features(df: pd.DataFrame, median_year: float) -> pd.DataFrame:
    """Apply cleaning and domain feature engineering matching the training notebook."""
    out = df.copy()

    for col, default_val in REQUIRED_RAW_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default_val

    out["TransactionDate"] = pd.to_datetime(out["TransactionDate"], errors="coerce")
    # Fallback to median valid date if parsing fails on an uploaded row
    if out["TransactionDate"].isna().any():
        out["TransactionDate"] = out["TransactionDate"].fillna(pd.Timestamp("2012-01-01"))

    out["ManufactureYear"] = pd.to_numeric(out["ManufactureYear"], errors="coerce")
    out["ManufactureYear"] = out["ManufactureYear"].replace(1001, np.nan).fillna(median_year)

    out["OperationalHoursMeter"] = pd.to_numeric(
        out["OperationalHoursMeter"], errors="coerce"
    ).fillna(0.0)

    out["SaleYear"] = out["TransactionDate"].dt.year
    out["SaleMonth"] = out["TransactionDate"].dt.month
    out["SaleQuarter"] = out["TransactionDate"].dt.quarter
    out["SaleWeek"] = out["TransactionDate"].dt.isocalendar().week.astype(int)
    out["SaleDay"] = out["TransactionDate"].dt.day
    out["SaleDayOfWeek"] = out["TransactionDate"].dt.dayofweek
    out["SaleDayOfYear"] = out["TransactionDate"].dt.dayofyear

    out["MachineAge"] = (out["SaleYear"] - out["ManufactureYear"]).clip(0, 100)
    out["MachineAgeSquared"] = out["MachineAge"] ** 2
    out["MachineAgeCube"] = out["MachineAge"] ** 3
    out["AgeLog"] = np.log1p(out["MachineAge"])
    out["IsOldMachine"] = (out["MachineAge"] >= 20).astype(int)

    out["HoursLog"] = np.log1p(out["OperationalHoursMeter"].clip(lower=0))
    out["HoursSquared"] = out["OperationalHoursMeter"] ** 2
    out["HoursPerYear"] = out["OperationalHoursMeter"] / (out["MachineAge"] + 1)
    out["HoursPerMonth"] = out["OperationalHoursMeter"] / ((out["MachineAge"] * 12) + 1)

    out["AgeHours"] = out["MachineAge"] * out["OperationalHoursMeter"]
    out["AgeHoursLog"] = np.log1p(out["AgeHours"].clip(lower=0))
    out["AgeHoursSqrt"] = np.sqrt(out["AgeHours"].clip(lower=0) + 1)

    out["YearAgeInteraction"] = out["SaleYear"] * out["MachineAge"]
    out["MonthAgeInteraction"] = out["SaleMonth"] * out["MachineAge"]
    out["QuarterAgeInteraction"] = out["SaleQuarter"] * out["MachineAge"]

    out["SaleMonthSin"] = np.sin(2 * np.pi * out["SaleMonth"] / 12)
    out["SaleMonthCos"] = np.cos(2 * np.pi * out["SaleMonth"] / 12)

    out.drop(columns=["TransactionDate"], inplace=True, errors="ignore")
    out.drop(columns=DROP_MISSING_COLS, inplace=True, errors="ignore")
    return out


def transform_for_inference(raw_df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    """Transform raw input rows into the exact 106-feature numeric matrix expected by models."""
    median_year: float = float(artifacts["median_year"])
    freq_maps: dict[str, dict[Any, int]] = artifacts["freq_maps"]
    te_maps: dict[str, dict[Any, float]] = artifacts["te_maps"]
    global_target_mean: float = float(artifacts["global_target_mean"])
    miss_cols: list[str] = artifacts["miss_cols"]
    num_medians: dict[str, float] = artifacts["num_medians"]
    le_mappings: dict[str, dict[str, int]] = artifacts["le_mappings"]
    feature_columns: list[str] = artifacts["feature_columns"]

    df = engineer_domain_features(raw_df, median_year=median_year)
    df.drop(columns=["TargetValue"], inplace=True, errors="ignore")

    for col in FREQ_COLS:
        if col in df.columns and col in freq_maps:
            df[f"{col}_FREQ"] = df[col].map(freq_maps[col]).fillna(0)

    for col in TARGET_ENCODE_COLS:
        if col in df.columns and col in te_maps:
            df[f"{col}_TE"] = df[col].map(te_maps[col]).fillna(global_target_mean)

    df.drop(columns=TARGET_ENCODE_COLS, inplace=True, errors="ignore")

    for col in miss_cols:
        if col in df.columns:
            df[f"{col}_MISS"] = df[col].isnull().astype(int)
        else:
            df[f"{col}_MISS"] = 1

    for col, med in num_medians.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

    for col, mapping in le_mappings.items():
        if col in df.columns:
            fallback = mapping.get("Missing", 0)
            series = df[col].fillna("Missing").astype(str)
            df[col] = series.map(mapping).fillna(fallback).astype(int)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    return df[feature_columns]


def predict_prices(
    raw_df: pd.DataFrame,
    artifacts: dict[str, Any],
    lgbm_model: Any | None = None,
    xgb_model: Any | None = None,
    lgb_weight: float = 0.70,
    xgb_weight: float = 0.30,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Run log-space inference and invert via expm1 to return selling prices."""
    features = transform_for_inference(raw_df, artifacts)

    lgb_log = lgbm_model.predict(features) if lgbm_model is not None else None
    xgb_log = xgb_model.predict(features) if xgb_model is not None else None

    if lgb_log is not None and xgb_log is not None:
        total_w = lgb_weight + xgb_weight
        pred_log = (lgb_weight * lgb_log + xgb_weight * xgb_log) / total_w
    elif lgb_log is not None:
        pred_log = lgb_log
    elif xgb_log is not None:
        pred_log = xgb_log
    else:
        raise ValueError("At least one trained model (LightGBM or XGBoost) must be loaded.")

    final_price = np.expm1(pred_log)
    lgb_price = np.expm1(lgb_log) if lgb_log is not None else None
    xgb_price = np.expm1(xgb_log) if xgb_log is not None else None
    return final_price, lgb_price, xgb_price
