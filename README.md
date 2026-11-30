# Heavy Equipment Selling Price Prediction

End-to-end machine learning regression pipeline and interactive **Streamlit** web application for predicting secondary-market selling prices of heavy industrial machinery.

- **Live Web App:** [Heavy Equipment Price Predictor](https://heavy-equipment-price.streamlit.app/)
- **Technical Report:** [`report/24f1002802-report-2026t2.pdf`](report/24f1002802-report-2026t2.pdf)
- **Training Notebook:** [`notebook/24f1002802-notebook-2026t2.ipynb`](notebook/24f1002802-notebook-2026t2.ipynb)

---

## Author

- **Name:** Shubham Yadav
- **Roll Number:** `24F1002802`
- **Course:** Machine Learning Project (Term 2, 2026)
- **Institution:** IIT Madras BS Degree Program
- **Email:** 24f1002802@ds.study.iitm.ac.in

---

## Problem Statement & Metric

The objective is to predict equipment auction selling prices (`TargetValue`) from historical transaction records and machine specifications, evaluated using **Root Mean Squared Logarithmic Error (RMSLE)**:

$$\mathrm{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\log(1+\hat{y}_i)-\log(1+y_i)\right)^2}$$

Applying `np.log1p(TargetValue)` during training aligns standard RMSE optimization directly with RMSLE while reducing target skewness from **`0.9700`** to **`-0.1983`**.

---

## Key Highlights & Pipeline

- **Dataset:** `138,701` training rows (`50` raw columns, `0` duplicates) and `15,000` test rows from the *Heavy Equipment Selling Price Prediction Challenge*.
- **Data Cleaning:** Replaced `14,719` anomalous `ManufactureYear == 1001` entries with the training median (`1998`), imputed `OperationalHoursMeter` missing values with `0`, and pruned columns exceeding `90%` missingness (`col4`, `col5`, `col18`, `col19`).
- **Feature Engineering (`106` final numeric features):**
  - Calendar & cyclic date features (`SaleYear`, `SaleMonth`, `SaleQuarter`, `SaleWeek`, `SaleDay`, `SaleDayOfWeek`, `SaleDayOfYear`, `SaleMonthSin`, `SaleMonthCos`)
  - Equipment age polynomials & threshold (`MachineAge`, `MachineAgeSquared`, `MachineAgeCube`, `AgeLog`, `IsOldMachine`)
  - Meter utilization & cross-interactions (`HoursLog`, `HoursSquared`, `HoursPerYear`, `HoursPerMonth`, `AgeHours`, `AgeHoursLog`, `AgeHoursSqrt`, `YearAgeInteraction`, `MonthAgeInteraction`, `QuarterAgeInteraction`)
  - Frequency encoding (`_FREQ` on 11 columns), 5-fold out-of-fold target encoding (`_TE` on 17 columns), missingness flags (`_MISS`), median/categorical imputation, and label encoding.

---

## Model Validation Results (85:15 Holdout Split)

| Rank | Model | Tuning Strategy | Validation RMSLE |
| :---: | :--- | :--- | :---: |
| 1 | **LightGBM** | `RandomizedSearchCV` (`n_iter=25, cv=3`) | **0.197855** |
| 2 | **XGBoost** | `RandomizedSearchCV` (`n_iter=25, cv=3`) | **0.198986** |
| 3 | **Random Forest** | Baseline (`n_estimators=500, max_depth=20`) | 0.218649 |

Both tuned models are retrained on the full `138,701`-row dataset and combined using a **70% LightGBM + 30% XGBoost** log-space weighted ensemble (`np.expm1(0.70 * lgbm + 0.30 * xgb)`).

---

## Live Application Features

1. **Price Estimator:** Single-machine valuation with dropdown inputs (`Manufacture Year`, `Model Series`, `Equipment Category` with full names, `Sale Region`) and optional advanced specs.
2. **Live Market Currency Converter:** Fetches real-time USD exchange rates (`INR ₹`, `EUR €`, `GBP £`, `AED`, `CAD`, `AUD`, `JPY`) and converts predictions on the fly.
3. **Batch CSV Upload:** Accepts custom CSVs (with 7 recommended columns shown on screen) or Kaggle `test.csv`, previews converted prices, and exports a clean 2-column Kaggle `submission.csv` (`TransactionID`, `TargetValue`).
4. **Model Performance:** Displays validation RMSLE benchmarks and LightGBM top-10 feature importances.

---

## Repository Structure

```text
MLP_Project_T22026/
├── deployment/
│   ├── .streamlit/config.toml
│   ├── artifacts/
│   │   ├── best_lgbm.joblib
│   │   ├── best_xgb.joblib
│   │   └── preprocessing_artifacts.joblib
│   ├── app.py                   # Streamlit web application
│   ├── preprocessing.py         # Feature engineering & inference pipeline
│   ├── export_artifacts.py      # Fast Kaggle artifact export helper
│   ├── requirements.txt
│   └── README.md
├── notebook/
│   └── 24f1002802-notebook-2026t2.ipynb
├── report/
│   └── 24f1002802-report-2026t2.pdf
└── README.md
```

---

## Run Locally

```bash
cd deployment
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For full deployment instructions and Kaggle artifact re-export steps, see [`deployment/README.md`](deployment/README.md).
