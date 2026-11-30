# Streamlit Deployment Guide — Heavy Equipment Price Predictor

Deployment files for the **LightGBM + XGBoost (70/30)** ensemble trained in [`../notebook/24f1002802-notebook-2026t2.ipynb`](../notebook/24f1002802-notebook-2026t2.ipynb).

- **Live App:** [heavy-equipment-price.streamlit.app](https://heavy-equipment-price.streamlit.app/)

---

## Folder Contents

```text
deployment/
├── .streamlit/
│   └── config.toml                    # Theme & upload limits (200 MB)
├── artifacts/
│   ├── best_lgbm.joblib               # Trained LightGBM model (~51.7 MiB)
│   ├── best_xgb.joblib                # Trained XGBoost model (~98.6 MiB)
│   └── preprocessing_artifacts.joblib # Saved encoding, median & UI choice maps
├── app.py                             # Streamlit dashboard (Estimator, Batch CSV, Metrics)
├── preprocessing.py                   # Shared feature engineering & inference logic
├── export_artifacts.py                # Fast Kaggle export helper (skips RandomizedSearchCV)
├── requirements.txt                   # Runtime dependencies
└── README.md
```

---

## Local Setup

```bash
cd deployment
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

---

## Deploying on Streamlit Community Cloud

1. Push this repository to a **public** GitHub repository (`24f1002802/MLP_Project_T22026`).
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Configure:
   - **Repository:** `24f1002802/MLP_Project_T22026`
   - **Branch:** `main`
   - **Main file path:** `deployment/app.py`
4. Click **Deploy**.

---

## Re-Exporting Model Artifacts from Kaggle

If you retrain the models on Kaggle and want fresh `.joblib` artifacts without re-running the 10-hour `RandomizedSearchCV`, run `preprocessing.py` and `export_artifacts.py` in Kaggle followed by:

```python
quick_train_and_export(
    raw_train_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv",
    raw_test_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv",
    output_dir="/kaggle/working/deployment_artifacts",
    train_xgb=True,
    use_gpu_for_xgb=False,
)
```
