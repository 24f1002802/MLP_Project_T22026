"""Clean, user-friendly Streamlit dashboard for Heavy Equipment Selling Price Prediction."""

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


@st.cache_resource(show_spinner="Loading prediction models...")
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


def _default_choice(ui_choices: dict[str, list[Any]], col: str, fallback: Any) -> Any:
    """Return the most common training value as a realistic default."""
    opts = ui_choices.get(col)
    if opts:
        return opts[0]
    return fallback


def _clean_select(label: str, options: list[Any], fallback: Any, key: str) -> str:
    """Render a clean dropdown populated from training data."""
    opts = [str(o) for o in options] if options else [str(fallback)]
    return st.selectbox(label, options=opts, index=0, key=key)


def main() -> None:
    st.set_page_config(
        page_title="Heavy Equipment Price Predictor",
        page_icon="🚜",
        layout="centered",
    )

    st.title("🚜 Heavy Equipment Price Predictor")
    st.write("Estimate heavy machinery auction selling prices using a tuned **LightGBM + XGBoost** ensemble.")

    artifacts, lgbm_model, xgb_model = load_models_and_artifacts()
    models_ready = artifacts is not None and (lgbm_model is not None or xgb_model is not None)

    if not models_ready:
        st.error(
            "Model files were not found in `deployment/artifacts/`. "
            "Add `preprocessing_artifacts.joblib`, `best_lgbm.joblib`, and `best_xgb.joblib` to start predicting."
        )
        st.stop()

    ui_choices = artifacts.get("ui_choices", {})

    tab_predict, tab_batch, tab_perf = st.tabs(
        ["Price Estimator", "Batch CSV Upload", "Model Performance"]
    )

    with tab_predict:
        with st.form("simple_price_form"):
            c1, c2 = st.columns(2)

            with c1:
                manufacture_year = st.number_input(
                    "Manufacture Year", min_value=1950, max_value=2026, value=2006, step=1
                )
                hours_meter = st.number_input(
                    "Operational Hours", min_value=0, max_value=500_000, value=3200, step=100
                )
                transaction_date = st.date_input(
                    "Sale Date", value=datetime.date(2012, 6, 15)
                )

            with c2:
                spec_base = _clean_select(
                    "Equipment Model / Base Class",
                    ui_choices.get("Spec_BaseClass", ["Missing"]),
                    "Missing",
                    key="spec_base",
                )
                inv_cat = _clean_select(
                    "Equipment Category",
                    ui_choices.get("InventoryGroupCategory", ["Missing"]),
                    "Missing",
                    key="inv_cat",
                )
                region_code = _clean_select(
                    "Sale Region",
                    ui_choices.get("RegionCode", ["Missing"]),
                    "Missing",
                    key="region",
                )

            with st.expander("Advanced Options (Optional)", expanded=False):
                a1, a2 = st.columns(2)
                with a1:
                    product_config_id = _clean_select(
                        "Product Config ID",
                        ui_choices.get("ProductConfigID", [4616]),
                        4616,
                        key="prod_cfg",
                    )
                    vendor_id = _clean_select(
                        "Vendor / Partner",
                        ui_choices.get("VendorPartnerID", ["GTX"]),
                        "GTX",
                        key="vendor",
                    )
                    func_class = _clean_select(
                        "Functional Classification",
                        ui_choices.get("FunctionalClassification", ["Missing"]),
                        "Missing",
                        key="func_cls",
                    )
                    cabin_type = _clean_select(
                        "Cabin Type",
                        ui_choices.get("CabinType", ["Missing"]),
                        "Missing",
                        key="cabin",
                    )
                with a2:
                    inv_desc = _clean_select(
                        "Group Description",
                        ui_choices.get("InventoryGroupDescription", ["Missing"]),
                        "Missing",
                        key="inv_desc",
                    )
                    spec_sub = _clean_select(
                        "Sub Class",
                        ui_choices.get("Spec_SubClass", ["Missing"]),
                        "Missing",
                        key="spec_sub",
                    )
                    drivetrain = _clean_select(
                        "Drivetrain Type",
                        ui_choices.get("DrivetrainType", ["Missing"]),
                        "Missing",
                        key="drivetrain",
                    )
                    util_tier = _clean_select(
                        "Utilization Tier",
                        ui_choices.get("UtilizationTier", ["Low", "Medium", "High"]),
                        "Low",
                        key="util",
                    )

                use_ensemble = st.checkbox(
                    "Use 70% LightGBM + 30% XGBoost Ensemble",
                    value=(lgbm_model is not None and xgb_model is not None),
                    disabled=(lgbm_model is None or xgb_model is None),
                )

            submitted = st.form_submit_button(
                "Estimate Selling Price", type="primary", use_container_width=True
            )

        if submitted:
            try:
                cfg_val: Any = int(product_config_id)
            except ValueError:
                cfg_val = str(product_config_id)

            row = pd.DataFrame(
                [
                    {
                        "TransactionID": 9999999,
                        "AssetID": 1001282,
                        "ProductConfigID": cfg_val,
                        "DataOriginCode": _default_choice(ui_choices, "DataOriginCode", "ACH138"),
                        "VendorPartnerID": vendor_id,
                        "ManufactureYear": int(manufacture_year),
                        "OperationalHoursMeter": float(hours_meter),
                        "UtilizationTier": np.nan if util_tier == "Missing" else util_tier,
                        "TransactionDate": transaction_date.isoformat(),
                        "Spec_FullDescriptor": "Missing",
                        "Spec_BaseClass": spec_base,
                        "Spec_SubClass": np.nan if spec_sub == "Missing" else spec_sub,
                        "Spec_ReleaseSeries": np.nan,
                        "Spec_VariantModifier": np.nan,
                        "AssetScaleFactor": _default_choice(ui_choices, "AssetScaleFactor", np.nan),
                        "FunctionalClassification": func_class,
                        "RegionCode": region_code,
                        "InventoryGroupCategory": inv_cat,
                        "InventoryGroupDescription": inv_desc,
                        "CabinType": cabin_type,
                        "Forks": _default_choice(ui_choices, "Forks", np.nan),
                        "DrivetrainType": np.nan if drivetrain == "Missing" else drivetrain,
                    }
                ]
            )

            active_xgb = xgb_model if use_ensemble else None
            final_p, lgb_p, xgb_p = predict_prices(
                row,
                artifacts=artifacts,
                lgbm_model=lgbm_model,
                xgb_model=active_xgb,
                lgb_weight=0.70,
                xgb_weight=0.30,
            )

            machine_age = max(0, min(100, transaction_date.year - int(manufacture_year)))

            st.success(f"### Estimated Selling Price: **${final_p[0]:,.0f}**")

            m1, m2, m3 = st.columns(3)
            m1.metric("Machine Age", f"{machine_age} yrs")
            m2.metric("Usage Rate", f"{hours_meter / (machine_age + 1):,.0f} hrs/yr")
            if lgb_p is not None and xgb_p is not None:
                m3.metric("Model Spread", f"${abs(lgb_p[0] - xgb_p[0]):,.0f}")
            else:
                m3.metric("Engine", "LightGBM")

    with tab_batch:
        st.write("Upload a CSV file matching the test dataset format to generate batch predictions.")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded is not None:
            raw_batch = pd.read_csv(uploaded, low_memory=False)
            st.caption(f"Loaded {len(raw_batch):,} rows.")

            if st.button("Predict All Rows", type="primary"):
                with st.spinner("Running predictions..."):
                    final_p, _, _ = predict_prices(
                        raw_batch,
                        artifacts=artifacts,
                        lgbm_model=lgbm_model,
                        xgb_model=xgb_model,
                        lgb_weight=0.70,
                        xgb_weight=0.30,
                    )
                    tx_ids = (
                        raw_batch["TransactionID"]
                        if "TransactionID" in raw_batch.columns
                        else pd.RangeIndex(1, len(raw_batch) + 1)
                    )
                    out_df = pd.DataFrame({"TransactionID": tx_ids, "TargetValue": final_p})

                c1, c2 = st.columns(2)
                c1.metric("Rows Predicted", f"{len(out_df):,}")
                c2.metric("Average Price", f"${out_df['TargetValue'].mean():,.0f}")
                st.dataframe(out_df.head(15), use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download submission.csv",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="submission.csv",
                    mime="text/csv",
                )

    with tab_perf:
        st.write("Validation RMSLE on the 85:15 holdout split (lower is better):")
        st.dataframe(VALIDATION_BENCHMARKS, use_container_width=True, hide_index=True)
        st.bar_chart(VALIDATION_BENCHMARKS.set_index("Model")["Validation RMSLE"])

        if lgbm_model is not None:
            st.write("Top 10 Most Important Features (LightGBM):")
            imp_series = pd.Series(
                lgbm_model.feature_importances_,
                index=artifacts["feature_columns"],
            ).nlargest(10)
            st.bar_chart(imp_series.sort_values(ascending=True))


if __name__ == "__main__":
    main()
