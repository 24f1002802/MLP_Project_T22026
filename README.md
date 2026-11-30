# Heavy Equipment Selling Price Prediction

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://heavy-equipment-price.streamlit.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Shubham%20Yadav-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/shubham-yadav-402483345/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#tech-stack)
[![LightGBM](https://img.shields.io/badge/Best%20RMSLE-0.197855%20(LightGBM)-059669)](#model-training-tuning--validation-results)

An end-to-end tabular machine learning pipeline and production **Streamlit** web application for predicting secondary-market auction selling prices of heavy industrial equipment, built as part of the **Machine Learning Project (MLP)** at **IIT Madras BS Degree Program**.

### Quick Links
- **Live Web App:** [heavy-equipment-price.streamlit.app](https://heavy-equipment-price.streamlit.app/)
- **Project Report (6-Page PDF):** [`report/24f1002802-report-2026t2.pdf`](report/24f1002802-report-2026t2.pdf)
- **Training Notebook:** [`notebook/24f1002802-notebook-2026t2.ipynb`](notebook/24f1002802-notebook-2026t2.ipynb)
- **Deployment Folder:** [`deployment/`](deployment/)

---

## Author

| Field | Details |
| :--- | :--- |
| **Name** | Shubham Yadav |
| **Roll Number** | `24F1002802` |
| **Program** | IIT Madras BS Degree Program (Data Science & Applications) |
| **Course** | Machine Learning Project (Term 2, 2026) |
| **Email** | 24f1002802@ds.study.iitm.ac.in |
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
   ├──► 1. EDA & Data Cleaning ──► Fix ManufactureYear=1001, impute meters, drop >90% missing cols
   ├──► 2. Feature Engineering ──► 24 domain features (calendar, cyclic, age, usage, interactions)
   ├──► 3. Encoding & Flags    ──► 11 _FREQ + 17 5-fold _TE + _MISS flags + LabelEncoder (106 cols)
   ├──► 4. Model Tuning        ──► RandomizedSearchCV (LightGBM & XGBoost) vs Random Forest
   ├──► 5. Final Ensemble      ──► 70% LightGBM + 30% XGBoost (retrained on full 138,701 rows)
   └──► 6. Cloud Deployment    ──► Compressed .joblib artifacts ──► Streamlit Community Cloud
```

---

## 3. Dataset Overview, EDA & Data Cleaning

- **Dataset Dimensions:** `train.csv` (`138,701` rows × `50` columns, `0` duplicate rows) and `test.csv` (`15,000` rows × `49` columns).
- **Target Distribution (`TargetValue`):** Ranges from **`$7,500`** to **`$142,000`** (mean **`$41,521.87`**, median **`$35,000.00`**).
- **Key Cleaning Steps:**
  - Parsed `TransactionDate` into datetime.
  - Identified **`14,719` anomalous `ManufactureYear == 1001`** sentinel records (`10.61%` of data) and imputed them with the valid training median (`1998`).
  - Filled missing `OperationalHoursMeter` values (`40.84%` missing) with `0`, preserving zero as a valid reading for new or unmetered equipment.
  - Pruned columns exceeding `90%` missingness: `col19` (`99.95%`), `col18` (`99.95%`), `col5` (`92.52%`), and `col4` (`92.52%`).

---

## 4. Feature Engineering & Encoding (`50` → `106` Features)

| Stage | Features Created | Details |
| :--- | :---: | :--- |
| **Calendar & Cyclic Time** | `9` | `SaleYear`, `SaleMonth`, `SaleQuarter`, `SaleWeek`, `SaleDay`, `SaleDayOfWeek`, `SaleDayOfYear`, `SaleMonthSin`, `SaleMonthCos` |
| **Equipment Age** | `5` | `MachineAge` (clipped `0–100`), `MachineAgeSquared`, `MachineAgeCube`, `AgeLog`, `IsOldMachine` (`>= 20` yrs) |
| **Meter Utilization** | `4` | `HoursLog`, `HoursSquared`, `HoursPerYear`, `HoursPerMonth` |
| **Cross-Interactions** | `6` | `AgeHours`, `AgeHoursLog`, `AgeHoursSqrt`, `YearAgeInteraction`, `MonthAgeInteraction`, `QuarterAgeInteraction` |
| **Frequency Encoding** | `11` | `_FREQ` counts on 11 high-cardinality categorical/ID columns (`0` for unseen test categories) |
| **5-Fold Target Encoding** | `17` | Out-of-fold `_TE` (`KFold(n_splits=5, shuffle=True, random_state=42)`) across 17 columns; raw columns dropped afterward |
| **Missingness Indicators** | `27` | Binary `_MISS` flags added prior to median / `'Missing'` imputation & `LabelEncoder` |

Final validated matrices: `X = (138701, 106)` and `test = (15000, 106)` with **`0` missing values** and **`0` object columns**.

---

## 5. Model Training, Tuning & Validation Results

Models were benchmarked on an **85:15 train-validation split** (`random_state=42`), with hyperparameter search performed via `RandomizedSearchCV(n_iter=25, cv=3, scoring='neg_root_mean_squared_error')`:

| Rank | Model | Best Configuration | Validation RMSLE | Improvement vs Baseline |
| :---: | :--- | :--- | :---: | :---: |
| **1** | **LightGBM** | `n_estimators=3000`, `num_leaves=511`, `learning_rate=0.02`, `subsample=0.8`, `colsample_bytree=0.7`, `min_child_samples=20` | **0.197855** | **-9.51%** |
| **2** | **XGBoost** | `n_estimators=3000`, `max_depth=12`, `learning_rate=0.01`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=7`, `reg_alpha=0.1`, `reg_lambda=2` | **0.198986** | **-8.99%** |
| **3** | **Random Forest** | `n_estimators=500`, `max_depth=20`, `min_samples_leaf=5` | `0.218649` | Baseline |

### Final Full-Data Ensemble & Top Feature Drivers
- Both `best_lgbm` and `best_xgb` were retrained on the full `138,701`-row dataset and blended in log-space:
  `pred_log = 0.70 * lgb_pred + 0.30 * xgb_pred` → `TargetValue = np.expm1(pred_log)`.
- **Top LightGBM Feature Importances:** `RegionCode_TE` (#1), `TransactionID` (#2), `SaleDay` (#3), `ProductConfigID_TE` (#4), `Spec_BaseClass_TE` (#5), `ProductConfigID_FREQ` (#6), `FunctionalClassification_TE` (#7), and `YearAgeInteraction` (#8).

---

## 6. Deployment & Live Web App

The trained pipeline is deployed on **Streamlit Community Cloud** at **[heavy-equipment-price.streamlit.app](https://heavy-equipment-price.streamlit.app/)**:

### Key App Capabilities (`deployment/app.py`)
- **Price Estimator (Single Machine):** Clean UI with `Manufacture Year` dropdown (`1950–2026`), `Operational Hours`, `Sale Date`, `Model Series (Base Class)`, human-readable **Equipment Category** labels (`Track Excavators (TEX)`, `Motor Graders (MG)`, `Wheel Loader (WL)`, `Track Type Tractors (TTT)`, `Backhoe Loaders (BL)`, `Skid Steer Loaders (SSL)`), `Sale Region`, and optional advanced specifications.
- **Live Market Currency Converter:** Fetches real-time USD exchange rates (`open.er-api.com` with `frankfurter.app` fallback, cached 1 hour) to display prices live in **`INR (₹)`**, **`USD ($)`**, **`EUR (€)`**, **`GBP (£)`**, **`AED`**, **`CAD`**, **`AUD`**, and **`JPY (¥)`**.
- **Batch CSV Upload:** Shows the 7 minimum recommended columns directly on the page, accepts either compact custom CSVs or Kaggle's full `test.csv`, displays converted prices on screen, and exports a clean 2-column **`submission.csv`** (`TransactionID`, `TargetValue`) compatible with Kaggle.
- **Model Performance Tab:** Displays validation RMSLE benchmarks and live LightGBM Top-10 feature importances.

### Artifact Export Pipeline (`deployment/export_artifacts.py`)
`export_artifacts.py` reproduces the deterministic preprocessing maps (`freq_maps`, `te_maps`, `num_medians`, `le_mappings`, `ui_choices`) and saves compressed artifacts (`compress=3`) into `deployment/artifacts/`:
- `best_lgbm.joblib` (~51.7 MiB)
- `best_xgb.joblib` (~98.6 MiB)
- `preprocessing_artifacts.joblib` (~0.56 MiB)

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
`Python 3.12` • `Pandas` • `NumPy` • `Scikit-learn` • `LightGBM` • `XGBoost` • `Joblib` • `Matplotlib` • `Seaborn` • `Streamlit`

### Run Locally
```bash
git clone https://github.com/24f1002802/MLP_Project_T22026.git
cd MLP_Project_T22026/deployment
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


