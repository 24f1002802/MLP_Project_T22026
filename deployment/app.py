"""Streamlit web application for Heavy Equipment Selling Price Prediction.

Supports:
1. Single Equipment Valuation (interactive form)
2. Batch CSV Prediction & submission.csv export
3. Project Benchmarks & Live LightGBM Feature Importance
"""

from __future__ import annotations

import datetime
import os
import pathlib
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import predict_prices

APP_DIR = pathlib.Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"

ARTIFACT_FILES = {
    "preprocessing": "preprocessing_artifacts.joblib",
    "lgbm": "best_lgbm.joblib",
    "xgb": "best_xgb.joblib",
}

VALIDATION_BENCHMARKS = pd.DataFrame(
    {
        "Model": ["LightGBM (Tuned)", "XGBoost (Tuned)", "Random Forest"],
        "Validation RMSLE": [0.197855, 0.198986, 0.218649],
        "Notes": [
            "Best single model (num_leaves=511, n_estimators=3000, lr=0.02)",
            "Regularized hist trees (max_depth=12, n_estimators=3000, lr=0.01)",
            "Baseline ensemble (n_estimators=500, max_depth=20)",
        ],
    }
)


def _get_hf_repo_id() -> str | None:
    """Read optional Hugging Face model repo ID from Streamlit secrets or environment."""
    env_repo = os.environ.get("HF_REPO_ID", "").strip()
    if env_repo:
        return env_repo
    try:
        secret_repo = st.secrets.get("HF_REPO_ID", "")
        if isinstance(secret_repo, str) and secret_repo.strip():
            return secret_repo.strip()
    except Exception:
        pass
    return None


def _resolve_artifact_path(filename: str) -> pathlib.Path | None:
    """Locate artifact locally under `artifacts/` or download from public HF Hub repo if configured."""
    local_path = ARTIFACTS_DIR / filename
    if local_path.exists():
        return local_path

    hf_repo_id = _get_hf_repo_id()
    if hf_repo_id:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=hf_repo_id, filename=filename)
            return pathlib.Path(downloaded)
        except Exception as exc:
            st.warning(f"Could not download `{filename}` from `{hf_repo_id}`: {exc}")
    return None


@st.cache_resource(show_spinner="Loading trained models and preprocessing maps...")
def load_models_and_artifacts() -> tuple[dict[str, Any] | None, Any | None, Any | None]:
    """Load preprocessing artifacts, LightGBM model, and XGBoost model once per session."""
    prep_path = _resolve_artifact_path(ARTIFACT_FILES["preprocessing"])
    if prep_path is None:
        return None, None, None

    artifacts = joblib.load(prep_path)

    lgbm_path = _resolve_artifact_path(ARTIFACT_FILES["lgbm"])
    xgb_path = _resolve_artifact_path(ARTIFACT_FILES["xgb"])

    lgbm_model = joblib.load(lgbm_path) if lgbm_path is not None else None
    xgb_model = joblib.load(xgb_path) if xgb_path is not None else None
    return artifacts, lgbm_model, xgb_model


def _select_or_custom(
    label: str,
    options: list[Any],
    default_val: Any,
    key: str,
    allow_custom: bool = True,
) -> Any:
    """Render a selectbox populated from training vocabularies with optional custom entry."""
    clean_opts = [str(o) for o in options] if options else [str(default_val)]
    if str(default_val) not in clean_opts:
        clean_opts = [str(default_val)] + clean_opts
    if allow_custom:
        clean_opts = clean_opts + ["Custom..."]

    choice = st.selectbox(label, options=clean_opts, index=0, key=f"{key}_sel")
    if allow_custom and choice == "Custom...":
        return st.text_input(f"{label} (Custom)", value=str(default_val), key=f"{key}_txt")
    return choice


def main() -> None:
    st.set_page_config(
        page_title="Heavy Equipment Price Predictor",
        page_icon="🚜",
        layout="wide",
    )

    st.title("Heavy Equipment Selling Price Predictor")
    st.caption(
        "IIT Madras BS Degree Program • Machine Learning Project (24F1002802) • "
        "LightGBM + XGBoost Weighted Log-Space Ensemble"
    )

    artifacts, lgbm_model, xgb_model = load_models_and_artifacts()
    models_ready = artifacts is not None and (lgbm_model is not None or xgb_model is not None)

    with st.sidebar:
        st.header("Inference Settings")
        available_modes: list[str] = []
        if lgbm_model is not None and xgb_model is not None:
            available_modes.append("Weighted Ensemble (70% LGBM + 30% XGB)")
        if lgbm_model is not None:
            available_modes.append("LightGBM Only (RMSLE 0.197855)")
        if xgb_model is not None:
            available_modes.append("XGBoost Only (RMSLE 0.198986)")

        if available_modes:
            selected_mode = st.radio("Prediction Engine", available_modes, index=0)
        else:
            selected_mode = "Unavailable"

        if "Ensemble" in selected_mode:
            lgb_w = st.slider("LightGBM Weight", min_value=0.0, max_value=1.0, value=0.70, step=0.05)
            xgb_w = round(1.0 - lgb_w, 2)
            st.caption(f"XGBoost Weight: **{xgb_w:.2f}**")
        else:
            lgb_w, xgb_w = 0.70, 0.30

        st.divider()
        st.subheader("Artifact Status")
        st.write(f"Preprocessing: {'✅' if artifacts is not None else '❌'}")
        st.write(f"LightGBM: {'✅' if lgbm_model is not None else '❌'}")
        st.write(f"XGBoost: {'✅' if xgb_model is not None else '❌'}")

    if not models_ready:
        st.warning(
            "Model artifacts are not yet present in `deployment/artifacts/` "
            "(and no `HF_REPO_ID` is configured). Export your trained models from Kaggle first "
            "using `export_artifacts.py`."
        )
        with st.expander("How to generate and attach your model artifacts (30 seconds)", expanded=True):
            st.markdown(
                """
                1. Run the helper in `deployment/export_artifacts.py` at the end of your Kaggle notebook:
                   ```python
                   from export_artifacts import export_deployment_artifacts

                   export_deployment_artifacts(
                       raw_train_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv",
                       raw_test_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv",
                       best_lgbm=best_lgbm,
                       best_xgb=best_xgb,
                       output_dir="/kaggle/working/deployment_artifacts",
                   )
                   ```
                2. Download `preprocessing_artifacts.joblib`, `best_lgbm.joblib`, and `best_xgb.joblib`
                   and place them into `deployment/artifacts/` (or upload them to a public Hugging Face
                   Model repo if >100 MB and set `HF_REPO_ID = "username/repo-name"` in `.streamlit/secrets.toml`).
                3. Refresh this app!
                """
            )

    tab_single, tab_batch, tab_insights = st.tabs(
        ["Single Equipment Valuation", "Batch CSV Prediction", "Model & Feature Insights"]
    )

    ui_choices = artifacts.get("ui_choices", {}) if artifacts else {}

    with tab_single:
        st.subheader("Estimate Equipment Auction / Selling Price")
        with st.form("single_equipment_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                manufacture_year = st.number_input(
                    "Manufacture Year", min_value=1920, max_value=2026, value=2006, step=1
                )
                hours_meter = st.number_input(
                    "Operational Hours Meter", min_value=0.0, max_value=2_000_000.0, value=3200.0, step=100.0
                )
                transaction_date = st.date_input(
                    "Transaction Date", value=datetime.date(2012, 6, 15)
                )
                product_config_id = _select_or_custom(
                    "ProductConfigID",
                    ui_choices.get("ProductConfigID", [4616, 88, 1948, 3550]),
                    4616,
                    key="prod_cfg",
                )
                asset_id = st.number_input("AssetID", min_value=1, max_value=10_000_000, value=1001282)

            with col2:
                spec_base = _select_or_custom(
                    "Spec_BaseClass",
                    ui_choices.get("Spec_BaseClass", ["Missing"]),
                    "Missing",
                    key="spec_base",
                )
                spec_sub = _select_or_custom(
                    "Spec_SubClass",
                    ui_choices.get("Spec_SubClass", ["Missing"]),
                    "Missing",
                    key="spec_sub",
                )
                func_class = _select_or_custom(
                    "FunctionalClassification",
                    ui_choices.get("FunctionalClassification", ["Missing"]),
                    "Missing",
                    key="func_cls",
                )
                inv_cat = _select_or_custom(
                    "InventoryGroupCategory",
                    ui_choices.get("InventoryGroupCategory", ["Missing"]),
                    "Missing",
                    key="inv_cat",
                )
                inv_desc = _select_or_custom(
                    "InventoryGroupDescription",
                    ui_choices.get("InventoryGroupDescription", ["Missing"]),
                    "Missing",
                    key="inv_desc",
                )

            with col3:
                region_code = _select_or_custom(
                    "RegionCode",
                    ui_choices.get("RegionCode", ["Missing"]),
                    "Missing",
                    key="region",
                )
                vendor_id = _select_or_custom(
                    "VendorPartnerID",
                    ui_choices.get("VendorPartnerID", ["GTX"]),
                    "GTX",
                    key="vendor",
                )
                cabin_type = _select_or_custom(
                    "CabinType",
                    ui_choices.get("CabinType", ["Missing"]),
                    "Missing",
                    key="cabin",
                )
                drivetrain = _select_or_custom(
                    "DrivetrainType",
                    ui_choices.get("DrivetrainType", ["Missing"]),
                    "Missing",
                    key="drivetrain",
                )
                util_tier = _select_or_custom(
                    "UtilizationTier",
                    ui_choices.get("UtilizationTier", ["Low", "Medium", "High"]),
                    "Low",
                    key="util",
                )

            with st.expander("Additional Optional Specifications"):
                opt1, opt2, opt3 = st.columns(3)
                with opt1:
                    data_origin = _select_or_custom(
                        "DataOriginCode",
                        ui_choices.get("DataOriginCode", ["ACH138"]),
                        "ACH138",
                        key="origin",
                    )
                    asset_scale = _select_or_custom(
                        "AssetScaleFactor",
                        ui_choices.get("AssetScaleFactor", ["Missing"]),
                        "Missing",
                        key="scale",
                    )
                with opt2:
                    forks = _select_or_custom(
                        "Forks",
                        ui_choices.get("Forks", ["None or Unspecified"]),
                        "None or Unspecified",
                        key="forks",
                    )
                    spec_full = st.text_input("Spec_FullDescriptor", value="Missing")
                with opt3:
                    spec_release = st.text_input("Spec_ReleaseSeries", value="Missing")
                    spec_variant = st.text_input("Spec_VariantModifier", value="Missing")

            submitted = st.form_submit_button("Predict Selling Price", type="primary", use_container_width=True)

        if submitted:
            if not models_ready:
                st.error("Cannot predict until model artifacts are loaded.")
            else:
                try:
                    cfg_val: Any = int(product_config_id)
                except ValueError:
                    cfg_val = str(product_config_id)

                row = pd.DataFrame(
                    [
                        {
                            "TransactionID": 9999999,
                            "AssetID": int(asset_id),
                            "ProductConfigID": cfg_val,
                            "DataOriginCode": data_origin,
                            "VendorPartnerID": vendor_id,
                            "ManufactureYear": int(manufacture_year),
                            "OperationalHoursMeter": float(hours_meter),
                            "UtilizationTier": np.nan if util_tier == "Missing" else util_tier,
                            "TransactionDate": transaction_date.isoformat(),
                            "Spec_FullDescriptor": spec_full,
                            "Spec_BaseClass": spec_base,
                            "Spec_SubClass": np.nan if spec_sub == "Missing" else spec_sub,
                            "Spec_ReleaseSeries": np.nan if spec_release == "Missing" else spec_release,
                            "Spec_VariantModifier": np.nan if spec_variant == "Missing" else spec_variant,
                            "AssetScaleFactor": np.nan if asset_scale == "Missing" else asset_scale,
                            "FunctionalClassification": func_class,
                            "RegionCode": region_code,
                            "InventoryGroupCategory": inv_cat,
                            "InventoryGroupDescription": inv_desc,
                            "CabinType": cabin_type,
                            "Forks": np.nan if forks == "Missing" else forks,
                            "DrivetrainType": np.nan if drivetrain == "Missing" else drivetrain,
                        }
                    ]
                )

                active_lgb = lgbm_model if ("Ensemble" in selected_mode or "LightGBM" in selected_mode) else None
                active_xgb = xgb_model if ("Ensemble" in selected_mode or "XGBoost" in selected_mode) else None

                final_p, lgb_p, xgb_p = predict_prices(
                    row,
                    artifacts=artifacts,
                    lgbm_model=active_lgb,
                    xgb_model=active_xgb,
                    lgb_weight=lgb_w,
                    xgb_weight=xgb_w,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Selling Price", f"${final_p[0]:,.2f}")
                if lgb_p is not None:
                    m2.metric("LightGBM Estimate", f"${lgb_p[0]:,.2f}")
                if xgb_p is not None:
                    m3.metric("XGBoost Estimate", f"${xgb_p[0]:,.2f}")

                machine_age = max(0, min(100, transaction_date.year - int(manufacture_year)))
                st.info(
                    f"Computed **MachineAge**: {machine_age} years | "
                    f"**Hours/Year**: {hours_meter / (machine_age + 1):,.1f}"
                )

    with tab_batch:
        st.subheader("Batch Prediction from CSV")
        st.write("Upload a CSV file matching the competition `test.csv` schema to generate predictions.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded is not None:
            raw_batch = pd.read_csv(uploaded, low_memory=False)
            st.write(f"Loaded **{len(raw_batch):,}** rows and **{raw_batch.shape[1]}** columns.")
            st.dataframe(raw_batch.head(5), use_container_width=True)

            if st.button("Run Batch Predictions", type="primary", disabled=not models_ready):
                with st.spinner("Engineering features and running inference..."):
                    active_lgb = lgbm_model if ("Ensemble" in selected_mode or "LightGBM" in selected_mode) else None
                    active_xgb = xgb_model if ("Ensemble" in selected_mode or "XGBoost" in selected_mode) else None

                    final_p, _, _ = predict_prices(
                        raw_batch,
                        artifacts=artifacts,
                        lgbm_model=active_lgb,
                        xgb_model=active_xgb,
                        lgb_weight=lgb_w,
                        xgb_weight=xgb_w,
                    )

                    tx_ids = (
                        raw_batch["TransactionID"]
                        if "TransactionID" in raw_batch.columns
                        else pd.RangeIndex(1, len(raw_batch) + 1)
                    )
                    out_df = pd.DataFrame({"TransactionID": tx_ids, "TargetValue": final_p})

                c1, c2, c3 = st.columns(3)
                c1.metric("Rows Predicted", f"{len(out_df):,}")
                c2.metric("Mean Predicted Price", f"${out_df['TargetValue'].mean():,.2f}")
                c3.metric("Median Predicted Price", f"${out_df['TargetValue'].median():,.2f}")

                st.dataframe(out_df.head(20), use_container_width=True)
                st.download_button(
                    label="Download submission.csv",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="submission.csv",
                    mime="text/csv",
                )

    with tab_insights:
        st.subheader("Validation Benchmarks (85:15 Holdout Split)")
        st.dataframe(VALIDATION_BENCHMARKS, use_container_width=True, hide_index=True)
        st.bar_chart(VALIDATION_BENCHMARKS.set_index("Model")["Validation RMSLE"])

        if lgbm_model is not None and artifacts is not None:
            st.subheader("Top 15 Feature Importances (Loaded LightGBM)")
            imp_series = pd.Series(
                lgbm_model.feature_importances_,
                index=artifacts["feature_columns"],
            ).nlargest(15)
            st.bar_chart(imp_series.sort_values(ascending=True))


if __name__ == "__main__":
    main()
