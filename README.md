# Heavy Equipment Selling Price Prediction

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://heavy-equipment-price.streamlit.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Shubham%20Yadav-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/shubham-yadav-402483345/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#tech-stack)
[![Ensemble](https://img.shields.io/badge/Best%20OOF%20RMSLE-0.195481%20(Ensemble)-059669)](#model-training-tuning--validation-results)

An end-to-end tabular machine learning pipeline and production **Streamlit** web application for predicting secondary-market auction selling prices of heavy industrial equipment, built as part of the **Machine Learning Project (MLP)** at **IIT Madras BS Degree Program**.

### Quick Links
- **Live Web App:** [heavy-equipment-price.streamlit.app](https://heavy-equipment-price.streamlit.app/)
- **Project Report (6-Page PDF):** [`report/24f1002802-report-2026t2.pdf`](report/24f1002802-report-2026t2.pdf)
- **Training Notebook:** [`24f1002802-notebook-2026t2(updated).ipynb`](24f1002802-notebook-2026t2(updated).ipynb)
- **Deployment Folder:** [`deployment/`](deployment/)

---


| Field | Details |
| :--- | :--- |
| **Name** | Shubham Yadav |
| **Roll Number** | `24F1002802` |
| **Program** | IIT Madras BS Degree Program (Data Science & Applications) |
| **Course** | Machine Learning Project (Term 2, 2026) |
| **LinkedIn** | [linkedin.com/in/shubham-yadav-402483345](https://www.linkedin.com/in/shubham-yadav-402483345/) |

---

## 1. Problem Statement & Evaluation Metric

The goal is to predict heavy machinery auction selling prices (`TargetValue`, in USD) using historical transaction logs, equipment specifications, usage meters, and regional market signals from the *Heavy Equipment Selling Price Prediction Challenge*.

Models are evaluated using **Root Mean Squared Logarithmic Error (RMSLE)**, which penalizes relative prediction errors symmetrically across low- and high-value machinery:

$$\mathrm{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\log(1+\hat{y}_i)-\log(1+y_i)\right)^2}$$

By transforming the training target as $y = \log(1 + \text{TargetValue})$ (`np.log1p`), standard RMSE tree-splitting loss aligns directly with RMSLE while reducing target skewness from **`0.9700`** to **`-0.1983`**. Predictions are inverted back to price space via $\hat{y} = \exp(\hat{y}_{\log}) - 1$ (`np.expm1`).

---

## 2. End-to-End Architecture

```text
Raw Kaggle CSVs (138,701 x 50)
   │
   ├──► 1. EDA & Data Cleaning ──► Drop TransactionID & >90% missing cols, _MISS/_IS_1001/_IS_ZERO flags,
   │                               99.5th-pct hours clipping, Spec_BaseClass group-median imputation
   ├──► 2. Feature Engineering ──► Temporal + DaysSinceStart, domain & relative group features
   ├──► 3. Leak-Free Encoding  ──► 12 _FREQ + train-only mapping + 5-fold smoothed log-TE (124 cols)
   ├──► 4. 5-Fold CV Models    ──► LightGBM, XGBoost, CatBoost vs Random Forest (early stopping)
   ├──► 5. Final Ensemble      ──► 35% LightGBM + 45% XGBoost + 20% CatBoost (OOF RMSLE: 0.195481)
   └──► 6. Cloud Deployment    ──► Compressed .joblib artifacts ──► Streamlit Community Cloud
```

---

## 3. Dataset Overview, EDA & Data Cleaning

- **Dataset Dimensions:** `train.csv` (`138,701` rows × `50` columns, `0` duplicate rows) and `test.csv` (`15,000` rows × `49` columns).
- **Target Distribution (`TargetValue`):** Ranges from **`$7,500`** to **`$142,000`** (mean **`$41,521.87`**, median **`$35,000.00`**).
- **Key Cleaning Steps:**
  - Dropped `TransactionID` from model features to eliminate monotonic ID leakage.
  - Created pre-imputation sentinel and missingness flags (`ManufactureYear_IS_1001`, `OperationalHoursMeter_IS_ZERO`, and `_MISS` indicators) before imputation so `OperationalHoursMeter` missingness (`40.84%`) is preserved.
  - Identified **`14,719` anomalous `ManufactureYear == 1001`** sentinel records (`10.61%` of data) and replaced them with `NaN` prior to `Spec_BaseClass` group-median imputation.
  - Clipped extreme `OperationalHoursMeter` outliers at the `99.5th` percentile of `train` and imputed missing values using `Spec_BaseClass` group medians (with global median fallback).
  - Pruned columns exceeding `90%` missingness: `col19` (`99.95%`), `col18` (`99.95%`), `col5` (`92.52%`), and `col4` (`92.52%`).

---

## 4. Feature Engineering & Encoding (`50` → `124` Features)

| Stage | Features Created | Details |
| :--- | :---: | :--- |
| **Calendar, Cyclic & Trend** | `8` | `SaleYear`, `SaleMonth`, `SaleQuarter`, `SaleDayOfWeek`, `SaleDayOfYear`, `SaleMonthSin`, `SaleMonthCos`, `DaysSinceStart` |
| **Equipment Age & Usage** | `6` | `MachineAge` (clipped `0–60`), `AgeLog`, `IsOldMachine` (`>= 20` yrs), `HoursLog`, `HoursPerYear`, `AgeHoursLog` |
| **Relative Group Benchmarks** | `4` | `BaseClass_Median_Age`, `Age_Diff_From_Base`, `BaseClass_Median_Hours`, `Hours_Ratio_To_Base` |
| **Sentinel & Missing Flags** | `29` | `ManufactureYear_IS_1001`, `OperationalHoursMeter_IS_ZERO`, plus `27` `_MISS` binary indicators |
| **Frequency Encoding** | `12` | `_FREQ` counts on 12 categorical/ID columns (`0` for unseen test categories) |
| **Train-Only Category Mapping** | `—` | Leak-free integer mapping fit strictly on `train` (`-1` for unseen categories); raw columns retained |
| **Smoothed Log-Target Encoding** | `17` | 5-fold OOF Bayesian smoothed (`smooth=10`) `_TE` in `log1p(TargetValue)` space across 17 columns |

Final validated matrices: **`124` features** with leak-free train-only encodings and smoothed log-target encoding computed strictly inside each CV fold.

---

## 5. Model Training, Tuning & Validation Results

Models were evaluated using **5-Fold Cross-Validation** (`KFold(n_splits=5, shuffle=True, random_state=42)`) with early stopping (`100` rounds) and nested out-of-fold smoothed log-target encoding:

| Rank | Model | Key Configuration | 5-Fold OOF RMSLE | Improvement vs Baseline |
| :---: | :--- | :--- | :---: | :---: |
| **1** | **Weighted Ensemble** | `0.35 * LightGBM + 0.45 * XGBoost + 0.20 * CatBoost` | **0.195481** | **-10.79%** |
| **2** | **LightGBM** | `n_estimators=4000` (early stop), `num_leaves=255`, `learning_rate=0.025`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_alpha=0.1`, `reg_lambda=1.0` | **0.196875** | **-10.15%** |
| **3** | **XGBoost** | `n_estimators=4000` (early stop), `max_depth=10`, `learning_rate=0.025`, `subsample=0.8`, `colsample_bytree=0.75`, `min_child_weight=5`, `reg_lambda=2.0` | **0.196892** | **-10.15%** |
| **4** | **CatBoost** | `iterations=4000` (early stop), `depth=8`, `learning_rate=0.04`, `loss_function='RMSE'` | **0.202041** | **-7.80%** |
| **5** | **Random Forest** | `n_estimators=200`, `max_depth=18`, `min_samples_leaf=5`, `max_samples=0.7` | `0.219127` | Baseline |

### Final Ensemble
- Out-of-fold grid search selected **`0.35 * LightGBM + 0.45 * XGBoost + 0.20 * CatBoost`** in log-space, achieving **0.195481 OOF RMSLE**:
  `pred_log = 0.35 * lgb_pred + 0.45 * xgb_pred + 0.20 * cat_pred` → `TargetValue = np.clip(np.expm1(pred_log), 0, None)`.

---

## 6. Deployment & Live Web App

The trained pipeline is deployed on **Streamlit Community Cloud** at **[heavy-equipment-price.streamlit.app](https://heavy-equipment-price.streamlit.app/)**:

### Key App Capabilities (`deployment/app.py`)
- **Price Estimator (Single Machine):** Clean UI with `Manufacture Year` dropdown (`1950–2026`), `Operational Hours`, `Sale Date`, `Model Series (Base Class)`, human-readable **Equipment Category** labels (`Track Excavators (TEX)`, `Motor Graders (MG)`, `Wheel Loader (WL)`, `Track Type Tractors (TTT)`, `Backhoe Loaders (BL)`, `Skid Steer Loaders (SSL)`), `Sale Region`, and optional advanced specifications.
- **Live Market Currency Converter:** Fetches real-time USD exchange rates (`open.er-api.com` with `frankfurter.app` fallback, cached 1 hour) to display prices live in **`INR (₹)`**, **`USD ($)`**, **`EUR (€)`**, **`GBP (£)`**, **`AED`**, **`CAD`**, **`AUD`**, and **`JPY (¥)`**.
- **Batch CSV Upload:** Shows the 7 minimum recommended columns directly on the page, accepts either compact custom CSVs or Kaggle's full `test.csv`, displays converted prices on screen, and exports a clean 2-column **`submission.csv`** (`TransactionID`, `TargetValue`) compatible with Kaggle.
- **Model Performance Tab:** Displays validation RMSLE benchmarks and live LightGBM Top-10 feature importances.

### Artifact Export Pipeline (`deployment/export_artifacts.py`)
`export_artifacts.py` reproduces the deterministic preprocessing maps (`freq_maps`, `cat_mappings`, `te_maps`, `group_medians`, `base_age_med`, `base_hrs_med`, `ui_choices`) and saves compressed artifacts (`compress=3`) into `deployment/artifacts/`:
- `best_lgbm.joblib` (~12.64 MB)
- `best_xgb.joblib` (~21.52 MB)
- `best_cat.joblib` (~3.06 MB)
- `preprocessing_artifacts.joblib` (~0.71 MB)

---

## 7. Repository Structure

```text
MLP_Project_T22026/
├── deployment/
│   ├── .streamlit/
│   │   └── config.toml                    # UI theme & 200 MB upload config
│   ├── artifacts/
│   │   ├── best_lgbm.joblib               # Trained LightGBM model
│   │   ├── best_xgb.joblib                # Trained XGBoost model
│   │   └── preprocessing_artifacts.joblib # Encoding, median & dropdown maps
│   ├── app.py                             # Streamlit web application
│   ├── preprocessing.py                   # Shared feature engineering & inference pipeline
│   ├── export_artifacts.py                # Fast Kaggle training & artifact exporter
│   ├── requirements.txt                   # Deployment Python dependencies
│  
├── notebook/
│   └── 24f1002802-notebook-2026t2.ipynb   # Full EDA, tuning & Kaggle submission notebook
├── report/
│   └── 24f1002802-report-2026t2.pdf       # 6-page technical project report
└── README.md
```

---

## 8. Tech Stack & Local Execution

### Tech Stack
`Python 3.12` • `Pandas` • `NumPy` • `Scikit-learn` • `LightGBM` • `XGBoost` • `CatBoost` • `Joblib` • `Matplotlib` • `Seaborn` • `Streamlit`

### Run Locally
```bash
git clone https://github.com/24f1002802/MLP_Project_T22026.git
cd MLP_Project_T22026/deployment
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


