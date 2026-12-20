"""Clean, user-friendly Streamlit dashboard for Heavy Equipment Selling Price Prediction."""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import pathlib
import urllib.request
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import predict_prices

APP_DIR = pathlib.Path(__file__).resolve().parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
REPORT_PATH = APP_DIR.parent / "report" / "24f1002802-report-2026t2.pdf"
REPORT_VIEW_URL = "https://github.com/24f1002802/MLP_Project_T22026/blob/main/report/24f1002802-report-2026t2.pdf"

ARTIFACT_FILES = {
    "preprocessing": "preprocessing_artifacts.joblib",
    "lgbm": "best_lgbm.joblib",
    "xgb": "best_xgb.joblib",
    "cat": "best_cat.joblib",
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
        "Model": [
            "Weighted Ensemble (35% LGBM + 45% XGB + 20% CatBoost)",
            "LightGBM (5-Fold OOF)",
            "XGBoost (5-Fold OOF)",
            "CatBoost (5-Fold OOF)",
            "Random Forest (5-Fold OOF)",
        ],
        "OOF RMSLE": [0.195481, 0.196875, 0.196892, 0.202041, 0.219127],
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
def load_models_and_artifacts() -> tuple[dict[str, Any] | None, Any | None, Any | None, Any | None]:
    """Load preprocessing artifacts, LightGBM, XGBoost, and CatBoost models once per session."""
    prep_path = _resolve_artifact_path(ARTIFACT_FILES["preprocessing"])
    if prep_path is None:
        return None, None, None, None

    artifacts = joblib.load(prep_path)
    lgbm_path = _resolve_artifact_path(ARTIFACT_FILES["lgbm"])
    xgb_path = _resolve_artifact_path(ARTIFACT_FILES["xgb"])
    cat_path = _resolve_artifact_path(ARTIFACT_FILES["cat"])

    lgbm_model = joblib.load(lgbm_path) if lgbm_path is not None else None
    xgb_model = joblib.load(xgb_path) if xgb_path is not None else None
    cat_model = joblib.load(cat_path) if cat_path is not None else None
    return artifacts, lgbm_model, xgb_model, cat_model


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


DELIMITER_OPTIONS: dict[str, str | None] = {
    "Auto-detect": None,
    "Comma (,)": ",",
    "Semicolon (;)": ";",
    "Tab (\\t)": "\t",
    "Colon (:)": ":",
    "Pipe (|)": "|",
    "Dot (.)": ".",
    "Custom...": "CUSTOM",
}


COLUMN_ALIASES: dict[str, list[str]] = {
    "ManufactureYear": ["manufactureyear", "year", "yearmade", "mfgyear", "modelyear", "prodyear", "manufacturingyear"],
    "OperationalHoursMeter": ["operationalhoursmeter", "hours", "hour", "meter", "meterhours", "operatinghours", "machinehours", "machinehourscurrentmeter", "usagehours", "operationalhours"],
    "TransactionDate": ["transactiondate", "date", "saledate", "auctiondate"],
    "Spec_BaseClass": ["specbaseclass", "baseclass", "model", "modelseries", "fibasemodel"],
    "InventoryGroupCategory": ["inventorygroupcategory", "category", "cat", "productgroup", "equipmentcategory", "groupcode"],
    "InventoryGroupDescription": ["inventorygroupdescription", "categorydesc", "productgroupdesc", "equipmenttype", "description"],
    "RegionCode": ["regioncode", "region", "state", "usstate", "location", "saleregion"],
    "TransactionID": ["transactionid", "id", "salesid", "txid"],
}


def _auto_map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Auto-detect and rename common column aliases to the expected model schema."""
    norm_to_orig = {re_norm: col for col in df.columns for re_norm in ["".join(ch for ch in str(col).lower() if ch.isalnum())]}
    rename_map: dict[str, str] = {}
    for target, aliases in COLUMN_ALIASES.items():
        if target in df.columns:
            continue
        for alias in aliases:
            if alias in norm_to_orig and norm_to_orig[alias] not in rename_map:
                rename_map[norm_to_orig[alias]] = target
                break
    return (df.rename(columns=rename_map) if rename_map else df), rename_map


def _detect_delimiter(sample_text: str) -> str:
    """Detect the most likely delimiter from common table separators without breaking decimals."""
    first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
    candidates = [",", ";", "\t", "|", ":"]
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters="".join(candidates))
        if dialect.delimiter in candidates:
            return dialect.delimiter
    except csv.Error:
        pass
    counts = {sep: first_line.count(sep) for sep in candidates}
    best_sep = max(counts, key=counts.get)
    return best_sep if counts[best_sep] > 0 else ","


def _read_uploaded_table(uploaded: Any, sep_choice: str | None) -> tuple[pd.DataFrame, str]:
    """Read an uploaded CSV/TSV file with auto-detected or user-chosen delimiter."""
    raw_bytes = uploaded.getvalue()
    text_sample = raw_bytes[:8192].decode("utf-8", errors="replace")
    sep = _detect_delimiter(text_sample) if sep_choice is None else sep_choice
    buf = io.BytesIO(raw_bytes)
    try:
        df = pd.read_csv(buf, sep=sep, low_memory=False)
    except UnicodeDecodeError:
        buf.seek(0)
        df = pd.read_csv(buf, sep=sep, encoding="latin-1", low_memory=False)
    return df, sep


def _sanitize_csv_cell(val: Any) -> Any:
    """Neutralize spreadsheet formula injection in string IDs before CSV export."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{val}"
    return val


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

    with st.sidebar:
        st.markdown("### 📑 Technical Report")
        st.link_button("📄 View Report ↗", REPORT_VIEW_URL, use_container_width=True)
        if REPORT_PATH.exists():
            st.download_button(
                "⬇️ Download Report (PDF)",
                data=REPORT_PATH.read_bytes(),
                file_name=REPORT_PATH.name,
                mime="application/pdf",
                use_container_width=True,
                key="sidebar_download_report",
            )
        st.divider()
        st.markdown("### 📊 About Dataset")
        st.link_button(
            "🏆 Kaggle Dataset ↗",
            "https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge",
            use_container_width=True,
        )
        st.caption(
            "- **Train:** `138,701` rows × `50` cols (`0` duplicates)\n"
            "- **Test:** `15,000` rows × `49` cols\n"
            "- **Date Range:** `1990-01-31` to `2013-04-28`\n"
            "- **Target (`TargetValue`):** `$7,500 – $142,000` (median `$35,000`)\n"
            "- **Metric:** `RMSLE` (`124` engineered features)"
        )

    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 0.6rem;">
            <h1 style="margin: 0; padding: 0; font-size: clamp(1.35rem, 3.8vw, 2.35rem); font-weight: 700; line-height: 1.15;">
                🚜 Heavy Equipment<br>Price Predictor
            </h1>
            <div style="flex-shrink: 0; border: 1px solid rgba(148, 163, 184, 0.4); border-radius: 12px; padding: 10px 14px; font-size: 0.82rem; line-height: 1.45; text-align: left; background: rgba(148, 163, 184, 0.06);">
                <div style="font-weight: 700; font-size: 0.92rem;">Shubham Yadav</div>
                <div style="opacity: 0.8; font-size: 0.78rem; margin-bottom: 6px; white-space: nowrap;">IIT Madras &middot; BS Data Science</div>
                <div style="display: flex; gap: 8px; flex-wrap: nowrap;">
                    <a href="https://github.com/24f1002802/MLP_Project_T22026" target="_blank" rel="noopener noreferrer"
                       style="display: inline-block; padding: 2px 9px; border-radius: 6px; border: 1px solid rgba(59, 130, 246, 0.45); color: #2563eb; text-decoration: none; font-weight: 600; font-size: 0.78rem; white-space: nowrap;">
                       GitHub &#8599;
                    </a>
                    <a href="https://www.linkedin.com/in/shubham-yadav-402483345/" target="_blank" rel="noopener noreferrer"
                       style="display: inline-block; padding: 2px 9px; border-radius: 6px; border: 1px solid rgba(59, 130, 246, 0.45); color: #2563eb; text-decoration: none; font-weight: 600; font-size: 0.78rem; white-space: nowrap;">
                       LinkedIn &#8599;
                    </a>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "Estimate heavy machinery auction selling prices using a 5-fold validated "
        "**LightGBM + XGBoost + CatBoost** ensemble."
    )

    artifacts, lgbm_model, xgb_model, cat_model = load_models_and_artifacts()
    models_ready = artifacts is not None and (
        lgbm_model is not None or xgb_model is not None or cat_model is not None
    )

    if not models_ready:
        st.error(
            "Model files were not found in `deployment/artifacts/`. "
            "Run `python deployment/export_artifacts.py` or add `preprocessing_artifacts.joblib` and model `.joblib` files."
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

    st.markdown(
        """
        <style>
        div[data-testid="stButton"] button,
        div[data-testid="stLinkButton"] a,
        div[data-testid="stDownloadButton"] button {
            border-radius: 9999px !important;
            font-weight: 600 !important;
            padding: 0.45rem 1rem !important;
        }
        div[data-testid="stButton"] button[kind="primary"] {
            background-color: #2563eb !important;
            border-color: #2563eb !important;
            color: #ffffff !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "predict"

    with st.container(border=True):
        nav1, nav2, nav3 = st.columns([1, 1.35, 1])
        with nav1:
            if st.button(
                "🚜 Price Estimator",
                type="primary" if st.session_state["active_tab"] == "predict" else "secondary",
                use_container_width=True,
                key="nav_predict",
            ):
                st.session_state["active_tab"] = "predict"
                st.rerun()
        with nav2:
            if st.button(
                "📂 Batch CSV Upload & Analysis",
                type="primary" if st.session_state["active_tab"] == "batch" else "secondary",
                use_container_width=True,
                key="nav_batch",
            ):
                st.session_state["active_tab"] = "batch"
                st.rerun()
        with nav3:
            if st.button(
                "📊 Model Performance",
                type="primary" if st.session_state["active_tab"] == "perf" else "secondary",
                use_container_width=True,
                key="nav_perf",
            ):
                st.session_state["active_tab"] = "perf"
                st.rerun()

    active_tab = st.session_state["active_tab"]

    if active_tab == "predict":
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

                has_ensemble = sum(m is not None for m in (lgbm_model, xgb_model, cat_model)) >= 2
                use_ensemble = st.checkbox(
                    "Use 35% LightGBM + 45% XGBoost + 20% CatBoost Ensemble",
                    value=has_ensemble,
                    disabled=not has_ensemble,
                )

            submitted = st.form_submit_button(
                "Estimate Selling Price", type="primary", use_container_width=True
            )

        if submitted:
            if transaction_date.year < int(manufacture_year):
                st.warning(
                    f"Sale Date ({transaction_date.year}) is earlier than Manufacture Year ({manufacture_year}); "
                    "MachineAge has been clamped to 0."
                )

            try:
                cfg_val: Any = int(product_config_id)
            except ValueError:
                cfg_val = str(product_config_id)

            row = pd.DataFrame(
                [
                    {
                        "AssetID": 0,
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
            active_cat = cat_model if use_ensemble else None
            final_p, lgb_p, xgb_p, cat_p = predict_prices(
                row,
                artifacts=artifacts,
                lgbm_model=lgbm_model,
                xgb_model=active_xgb,
                cat_model=active_cat,
                lgb_weight=0.35,
                xgb_weight=0.45,
                cat_weight=0.20,
            )

            machine_age = max(0, min(60, transaction_date.year - int(manufacture_year)))
            model_preds = [p for p in (lgb_p, xgb_p, cat_p) if p is not None]
            spread_usd = float(max(p[0] for p in model_preds) - min(p[0] for p in model_preds)) if len(model_preds) > 1 else None
            st.session_state["last_pred"] = {
                "final_usd": float(final_p[0]),
                "spread_usd": spread_usd,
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
            if lp.get("spread_usd") is not None:
                spread_str = _format_currency(lp["spread_usd"], cur_code, cur_symbol, cur_rate)
                m3.metric("Model Spread", spread_str)
            else:
                m3.metric("Engine", "LightGBM")

    elif active_tab == "batch":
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
        up_col1, up_col2 = st.columns([2, 1])
        with up_col1:
            uploaded = st.file_uploader("Choose a CSV / TSV file", type=["csv", "tsv", "txt"])
        with up_col2:
            sep_label = st.selectbox(
                "Delimiter",
                options=list(DELIMITER_OPTIONS.keys()),
                index=0,
                help="Auto-detects comma (,), semicolon (;), tab (\\t), colon (:), and pipe (|). Use Dot (.) or Custom... for others.",
            )
            custom_sep = ""
            if DELIMITER_OPTIONS[sep_label] == "CUSTOM":
                custom_sep = st.text_input("Custom delimiter", value="~", max_chars=5)

        if uploaded is not None:
            chosen_sep = custom_sep if DELIMITER_OPTIONS[sep_label] == "CUSTOM" else DELIMITER_OPTIONS[sep_label]
            if DELIMITER_OPTIONS[sep_label] == "CUSTOM" and not chosen_sep:
                st.error("Please enter a custom delimiter character (e.g. `~`, `^`, or space) to parse the file.")
                raw_batch = None
                used_sep = ","
            else:
                try:
                    raw_batch, used_sep = _read_uploaded_table(uploaded, chosen_sep)
                except Exception as exc:
                    st.error(
                        f"**Could not parse file with delimiter `{chosen_sep or 'auto'}`:** {exc}\n\n"
                        "**Solution:** Select the matching delimiter from the **Delimiter** dropdown "
                        "(or choose **Custom...** to enter separators like `~` or `^`), or re-save the file as standard comma-separated CSV (UTF-8)."
                    )
                    raw_batch = None
                    used_sep = ","

            if raw_batch is not None:
                if raw_batch.empty:
                    st.warning("Uploaded file is empty.")
                elif raw_batch.shape[1] == 1:
                    st.error(
                        f"**Only 1 column detected** (`{raw_batch.columns[0]}`), which usually means the file uses a "
                        f"different delimiter than `{used_sep}`.\n\n"
                        "**Solution:** Choose the correct separator in the **Delimiter** dropdown (or select **Custom...** "
                        "and enter your delimiter such as `~`, `^`, or space), or re-export the file as comma-separated `.csv`."
                    )
                else:
                    raw_batch, auto_mapped = _auto_map_columns(raw_batch)
                    if auto_mapped:
                        mapped_str = ", ".join(f"`{src}` → `{dst}`" for src, dst in auto_mapped.items())
                        st.info(f"Auto-detected & mapped columns: {mapped_str}")

                    recommended_list = min_cols_guide["Column Name"].tolist()
                    recommended = set(recommended_list)
                    pre_present = recommended.intersection(raw_batch.columns)

                    with st.expander(
                        "Map Columns Manually (for custom column names)",
                        expanded=(len(pre_present) == 0),
                    ):
                        st.caption(
                            "If your CSV uses different column names, match them to the expected fields below."
                        )
                        all_map_targets = recommended_list + ["TransactionID"]
                        if st.button("Reset to Auto-Detected Columns", key="reset_col_map"):
                            for target_col in all_map_targets:
                                st.session_state[f"map_{target_col}"] = (
                                    target_col if target_col in raw_batch.columns else "(Not mapped)"
                                )
                            st.rerun()

                        col_choices = ["(Not mapped)"] + list(raw_batch.columns)
                        manual_rename: dict[str, str] = {}
                        duplicate_sources: list[str] = []
                        m_cols = st.columns(2)
                        for idx, target_col in enumerate(all_map_targets):
                            default_idx = col_choices.index(target_col) if target_col in raw_batch.columns else 0
                            with m_cols[idx % 2]:
                                picked = st.selectbox(
                                    target_col,
                                    options=col_choices,
                                    index=default_idx,
                                    key=f"map_{target_col}",
                                )
                            if picked != "(Not mapped)" and picked != target_col:
                                if picked in manual_rename:
                                    duplicate_sources.append(picked)
                                else:
                                    manual_rename[picked] = target_col
                        if duplicate_sources:
                            st.warning(
                                f"Column(s) {', '.join(f'`{c}`' for c in duplicate_sources)} selected multiple times; "
                                "only the first mapping was applied."
                            )
                        if manual_rename:
                            # Drop existing target names before renaming to prevent duplicate columns
                            overwrite_targets = [
                                dst for dst in manual_rename.values() if dst in raw_batch.columns and dst not in manual_rename
                            ]
                            if overwrite_targets:
                                raw_batch = raw_batch.drop(columns=overwrite_targets)
                            raw_batch = raw_batch.rename(columns=manual_rename)

                    present = recommended.intersection(raw_batch.columns)
                    missing_rec = [c for c in recommended_list if c not in present]
                    sep_display = "\\t" if used_sep == "\t" else used_sep
                    st.caption(
                        f"Loaded {len(raw_batch):,} rows × {raw_batch.shape[1]} columns "
                        f"({len(present)}/7 recommended columns matched, delimiter: `{sep_display}`)."
                    )

                    if not present:
                        st.error(
                            "**Incompatible or unmapped dataset (0/7 heavy-equipment columns matched).**\n\n"
                            "This model predicts **heavy equipment selling prices** and cannot score unrelated datasets "
                            "(e.g., customer or marketing tables) because all equipment features would fall back to constants.\n\n"
                            "**Solution:** If this is equipment data with custom headers, map your columns in **Map Columns Manually** above; "
                            "otherwise upload a heavy-equipment CSV."
                        )
                    else:
                        if missing_rec:
                            st.warning(
                                f"Partial columns ({len(present)}/7 matched). Missing: {', '.join(f'`{c}`' for c in missing_rec)}. "
                                "Missing fields will be auto-imputed (`Spec_BaseClass` medians / `'Missing'` flags)."
                            )
                        if st.button("Predict All Rows", type="primary"):
                            with st.spinner("Running predictions..."):
                                final_p, _, _, _ = predict_prices(
                                    raw_batch,
                                    artifacts=artifacts,
                                    lgbm_model=lgbm_model,
                                    xgb_model=xgb_model,
                                    cat_model=cat_model,
                                    lgb_weight=0.35,
                                    xgb_weight=0.45,
                                    cat_weight=0.20,
                                )
                                tx_ids = (
                                    raw_batch["TransactionID"].map(_sanitize_csv_cell)
                                    if "TransactionID" in raw_batch.columns
                                    else pd.RangeIndex(1, len(raw_batch) + 1)
                                )
                                submission_df = pd.DataFrame({"TransactionID": tx_ids, "TargetValue": final_p})
                                preview_df = submission_df.copy()
                                if cur_code != "USD":
                                    preview_df[f"TargetValue_{cur_code}"] = final_p * cur_rate

                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Rows Predicted", f"{len(submission_df):,}")
                            c2.metric(
                                f"Average ({cur_code})",
                                _format_currency(float(submission_df["TargetValue"].mean()), cur_code, cur_symbol, cur_rate),
                            )
                            c3.metric(
                                f"Median ({cur_code})",
                                _format_currency(float(submission_df["TargetValue"].median()), cur_code, cur_symbol, cur_rate),
                            )
                            c4.metric(
                                f"Max ({cur_code})",
                                _format_currency(float(submission_df["TargetValue"].max()), cur_code, cur_symbol, cur_rate),
                            )

                            st.markdown("**Batch Price Distribution**")
                            converted_vals = final_p * cur_rate
                            if len(converted_vals) >= 2 and float(converted_vals.max()) > float(converted_vals.min()):
                                counts, edges = np.histogram(converted_vals, bins=min(12, max(4, len(converted_vals) // 5)))
                                bin_labels = [
                                    f"{cur_symbol}{edges[i]:,.0f}-{cur_symbol}{edges[i + 1]:,.0f}"
                                    for i in range(len(counts))
                                ]
                                dist_df = pd.DataFrame({"Price Range": bin_labels, "Machines": counts}).set_index("Price Range")
                                st.bar_chart(dist_df)

                            group_col = (
                                "InventoryGroupCategory"
                                if "InventoryGroupCategory" in raw_batch.columns
                                else ("Spec_BaseClass" if "Spec_BaseClass" in raw_batch.columns else None)
                            )
                            if group_col is not None:
                                st.markdown(f"**Breakdown by `{group_col}` (Top 10)**")
                                grp_df = (
                                    pd.DataFrame({group_col: raw_batch[group_col].fillna("Missing").astype(str), "Price": converted_vals})
                                    .groupby(group_col, as_index=False)["Price"]
                                    .agg(Count="count", Avg_Price="mean")
                                    .sort_values("Count", ascending=False)
                                    .head(10)
                                )
                                grp_df[f"Avg Price ({cur_code})"] = grp_df["Avg_Price"].map(lambda v: f"{cur_symbol}{v:,.0f}")
                                st.dataframe(grp_df[[group_col, "Count", f"Avg Price ({cur_code})"]], use_container_width=True, hide_index=True)

                            st.markdown("**Predictions Preview**")
                            st.dataframe(preview_df.head(15), use_container_width=True, hide_index=True)
                            st.download_button(
                                label="Download submission.csv (Kaggle 2-column format)",
                                data=submission_df.to_csv(index=False).encode("utf-8"),
                                file_name="submission.csv",
                                mime="text/csv",
                            )

    else:
        st.write("5-Fold Out-of-Fold (OOF) RMSLE across models (lower is better):")
        st.dataframe(VALIDATION_BENCHMARKS, use_container_width=True, hide_index=True)
        st.bar_chart(VALIDATION_BENCHMARKS.set_index("Model")["OOF RMSLE"])

        if lgbm_model is not None:
            st.write("Top 10 Most Important Features (LightGBM):")
            imp_series = pd.Series(
                lgbm_model.feature_importances_,
                index=artifacts["feature_columns"],
            ).nlargest(10)
            st.bar_chart(imp_series.sort_values(ascending=True))


if __name__ == "__main__":
    main()
