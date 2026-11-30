"""Clean, user-friendly Streamlit dashboard for Heavy Equipment Selling Price Prediction."""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import urllib.request
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import REQUIRED_RAW_DEFAULTS, predict_prices

RECOMMENDED_BATCH_COLS: tuple[str, ...] = (
    "ManufactureYear",
    "OperationalHoursMeter",
    "TransactionDate",
    "Spec_BaseClass",
    "InventoryGroupCategory",
    "InventoryGroupDescription",
    "RegionCode",
)
EQUIPMENT_FEATURE_COLS: set[str] = set(REQUIRED_RAW_DEFAULTS.keys()) - {"TransactionID", "AssetID"}

APP_DIR = pathlib.Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"

ARTIFACT_FILES = {
    "preprocessing": "preprocessing_artifacts.joblib",
    "lgbm": "best_lgbm.joblib",
    "xgb": "best_xgb.joblib",
}

CATEGORY_LABELS: dict[str, tuple[str, str]] = {
    "Track Excavators (TEX)": ("TEX", "Track Excavators"),
    "Motor Graders (MG)": ("MG", "Motor Graders"),
    "Wheel Loader (WL)": ("WL", "Wheel Loader"),
    "Track Type Tractors (TTT)": ("TTT", "Track Type Tractors"),
    "Backhoe Loaders (BL)": ("BL", "Backhoe Loaders"),
    "Skid Steer Loaders (SSL)": ("SSL", "Skid Steer Loaders"),
}

CURRENCY_OPTIONS: dict[str, tuple[str, str]] = {
    "USD ($)": ("USD", "$"),
    "INR (₹)": ("INR", "₹"),
    "EUR (€)": ("EUR", "€"),
    "GBP (£)": ("GBP", "£"),
    "AED (د.إ)": ("AED", "AED "),
    "CAD (C$)": ("CAD", "C$"),
    "AUD (A$)": ("AUD", "A$"),
    "JPY (¥)": ("JPY", "¥"),
}

FALLBACK_USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.5,
    "EUR": 0.92,
    "GBP": 0.79,
    "AED": 3.6725,
    "CAD": 1.40,
    "AUD": 1.54,
    "JPY": 154.0,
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


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_usd_rates() -> tuple[dict[str, float], str, bool]:
    """Fetch live USD exchange rates from free public market APIs (cached 1 hour)."""
    endpoints = [
        ("https://open.er-api.com/v6/latest/USD", "rates", "open.er-api.com"),
        ("https://api.frankfurter.app/latest?from=USD", "rates", "frankfurter.app"),
    ]
    for url, key, source_name in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rates = payload.get(key, {})
            if isinstance(rates, dict) and rates:
                merged = dict(FALLBACK_USD_RATES)
                for code, val in rates.items():
                    if isinstance(val, (int, float)) and val > 0:
                        merged[str(code).upper()] = float(val)
                merged["USD"] = 1.0
                updated = str(
                    payload.get("time_last_update_utc")
                    or payload.get("date")
                    or "Live"
                )
                return merged, f"{source_name} ({updated})", True
        except Exception:
            continue
    return dict(FALLBACK_USD_RATES), "Offline fallback estimate", False


def _format_currency(amount_usd: float, code: str, symbol: str, rate: float) -> str:
    """Format a USD prediction into the chosen currency."""
    converted = amount_usd * rate
    return f"{symbol}{converted:,.0f}"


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
    usd_rates, rate_source, is_live_rate = fetch_live_usd_rates()

    cur_col1, cur_col2 = st.columns([1, 2])
    with cur_col1:
        selected_currency = st.selectbox(
            "Display Currency",
            options=list(CURRENCY_OPTIONS.keys()),
            index=1,  # Default to INR (₹) with live USD->INR conversion; USD ($) is one click away
            key="display_currency",
        )
    cur_code, cur_symbol = CURRENCY_OPTIONS[selected_currency]
    cur_rate = usd_rates.get(cur_code, 1.0)
    with cur_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if cur_code == "USD":
            st.caption(f"Base model currency: **USD** (1 USD = {usd_rates.get('INR', 84.5):.2f} INR • {rate_source})")
        else:
            status_tag = "Live rate" if is_live_rate else "Estimated rate"
            st.caption(f"{status_tag}: **1 USD = {cur_rate:,.2f} {cur_code}** • Source: {rate_source}")

    tab_predict, tab_batch, tab_perf = st.tabs(
        ["Price Estimator", "Batch CSV Upload", "Model Performance"]
    )

    with tab_predict:
        with st.form("simple_price_form"):
            c1, c2 = st.columns(2)

            with c1:
                year_options = list(range(2026, 1949, -1))
                manufacture_year = st.selectbox(
                    "Manufacture Year",
                    options=year_options,
                    index=year_options.index(2006),
                    key="manufacture_year",
                )
                hours_meter = st.number_input(
                    "Operational Hours", min_value=0, max_value=500_000, value=3200, step=100
                )
                transaction_date = st.date_input(
                    "Sale Date", value=datetime.date(2012, 6, 15)
                )

            with c2:
                spec_base = st.selectbox(
                    "Model Series (Base Class)",
                    options=[str(o) for o in ui_choices.get("Spec_BaseClass", ["320"])],
                    index=0,
                    key="spec_base",
                    help="Equipment model series such as 320, D6, 950, PC200, or 580.",
                )
                selected_cat_label = st.selectbox(
                    "Equipment Category",
                    options=list(CATEGORY_LABELS.keys()),
                    index=0,
                    key="inv_cat_label",
                )
                inv_cat, inv_desc = CATEGORY_LABELS[selected_cat_label]
                region_code = _clean_select(
                    "Sale Region (US State)",
                    ui_choices.get("RegionCode", ["Florida"]),
                    "Florida",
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
            st.session_state["last_pred"] = {
                "final_usd": float(final_p[0]),
                "lgb_usd": float(lgb_p[0]) if lgb_p is not None else None,
                "xgb_usd": float(xgb_p[0]) if xgb_p is not None else None,
                "machine_age": machine_age,
                "hours_meter": float(hours_meter),
            }

        if "last_pred" in st.session_state:
            lp = st.session_state["last_pred"]
            converted_str = _format_currency(lp["final_usd"], cur_code, cur_symbol, cur_rate)
            if cur_code == "USD":
                st.success(f"### Estimated Selling Price: **{converted_str}**")
            else:
                st.success(
                    f"### Estimated Selling Price: **{converted_str}** "
                    f"*(USD ${lp['final_usd']:,.0f})*"
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Machine Age", f"{lp['machine_age']} yrs")
            m2.metric("Usage Rate", f"{lp['hours_meter'] / (lp['machine_age'] + 1):,.0f} hrs/yr")
            if lp["lgb_usd"] is not None and lp["xgb_usd"] is not None:
                spread_str = _format_currency(
                    abs(lp["lgb_usd"] - lp["xgb_usd"]), cur_code, cur_symbol, cur_rate
                )
                m3.metric("Model Spread", spread_str)
            else:
                m3.metric("Engine", "LightGBM")

    with tab_batch:
        st.write(
            "Upload a CSV file containing the **7 minimum recommended columns** below for accurate predictions "
            "(or upload the full Kaggle `test.csv`). Any omitted optional columns are filled automatically."
        )
        min_cols_guide = pd.DataFrame(
            [
                {"Column Name": "ManufactureYear", "Example": "2006", "Description": "Year equipment was manufactured"},
                {"Column Name": "OperationalHoursMeter", "Example": "3200", "Description": "Operating meter hours"},
                {"Column Name": "TransactionDate", "Example": "2012-06-15", "Description": "Sale / auction date (YYYY-MM-DD)"},
                {"Column Name": "Spec_BaseClass", "Example": "320, D6, 950", "Description": "Equipment model series"},
                {"Column Name": "InventoryGroupCategory", "Example": "TEX, MG, WL, TTT, BL, SSL", "Description": "Short equipment category code"},
                {"Column Name": "InventoryGroupDescription", "Example": "Track Excavators", "Description": "Full equipment category name"},
                {"Column Name": "RegionCode", "Example": "Florida, Texas", "Description": "US sale state / region"},
            ]
        )
        st.markdown("**Minimum Recommended Columns for Better Prediction**")
        st.dataframe(min_cols_guide, use_container_width=True, hide_index=True)
        st.caption(
            "Optional columns for even higher accuracy: `TransactionID`, `ProductConfigID`, "
            "`FunctionalClassification`, `VendorPartnerID`, `CabinType`, `DrivetrainType`, `UtilizationTier`."
        )
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded is not None:
            raw_batch = None
            try:
                raw_batch = pd.read_csv(uploaded, low_memory=False)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                st.error(
                    f"Could not read this file as a valid CSV ({type(exc).__name__}). "
                    "Please upload a properly formatted UTF-8 `.csv` file."
                )
            except Exception as exc:
                st.error(f"Unexpected error reading CSV file: {exc}")

            if raw_batch is not None:
                if raw_batch.empty:
                    st.error("The uploaded CSV file has 0 data rows.")
                else:
                    matched_cols = [c for c in raw_batch.columns if c in EQUIPMENT_FEATURE_COLS]
                    if len(matched_cols) < 2:
                        st.error(
                            "This CSV does not match the heavy equipment dataset schema. "
                            "Include at least 2 equipment columns such as `ManufactureYear`, "
                            "`OperationalHoursMeter`, `TransactionDate`, `Spec_BaseClass`, "
                            "`InventoryGroupCategory`, `InventoryGroupDescription`, or `RegionCode`."
                        )
                    else:
                        missing_rec = [c for c in RECOMMENDED_BATCH_COLS if c not in raw_batch.columns]
                        st.caption(f"Loaded {len(raw_batch):,} rows and {raw_batch.shape[1]} columns.")
                        if missing_rec:
                            st.warning(
                                "Missing recommended columns (defaults will be used, which may reduce accuracy): "
                                + ", ".join(f"`{c}`" for c in missing_rec)
                            )

                        if st.button("Predict All Rows", type="primary"):
                            chunk_size = 10_000
                            total_rows = len(raw_batch)
                            preds_list: list[np.ndarray] = []

                            if total_rows > chunk_size:
                                progress = st.progress(0.0, text="Running chunked predictions...")
                                for start in range(0, total_rows, chunk_size):
                                    end = min(start + chunk_size, total_rows)
                                    chunk_p, _, _ = predict_prices(
                                        raw_batch.iloc[start:end],
                                        artifacts=artifacts,
                                        lgbm_model=lgbm_model,
                                        xgb_model=xgb_model,
                                        lgb_weight=0.70,
                                        xgb_weight=0.30,
                                    )
                                    preds_list.append(chunk_p)
                                    progress.progress(
                                        end / total_rows,
                                        text=f"Predicted {end:,} / {total_rows:,} rows...",
                                    )
                                progress.empty()
                                final_p = np.concatenate(preds_list)
                            else:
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
                                else pd.RangeIndex(1, total_rows + 1)
                            )
                            submission_df = pd.DataFrame({"TransactionID": tx_ids, "TargetValue": final_p})
                            preview_df = submission_df.copy()
                            if cur_code != "USD":
                                preview_df[f"TargetValue_{cur_code}"] = final_p * cur_rate

                            c1, c2 = st.columns(2)
                            c1.metric("Rows Predicted", f"{len(submission_df):,}")
                            avg_str = _format_currency(
                                float(submission_df["TargetValue"].mean()), cur_code, cur_symbol, cur_rate
                            )
                            c2.metric(f"Average Price ({cur_code})", avg_str)

                            shown_n = min(15, len(preview_df))
                            st.caption(
                                f"Showing first {shown_n} of {len(preview_df):,} rows "
                                "(download `submission.csv` for all rows)."
                            )
                            st.dataframe(preview_df.head(15), use_container_width=True, hide_index=True)
                            st.download_button(
                                label="Download submission.csv (Kaggle 2-column format)",
                                data=submission_df.to_csv(index=False).encode("utf-8"),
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
