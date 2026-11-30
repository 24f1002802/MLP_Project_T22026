# Heavy Equipment Selling Price Predictor — Streamlit Deployment

This folder contains everything required to deploy the trained **LightGBM + XGBoost** ensemble from `notebook/24f1002802-notebook-2026t2.ipynb` for free on **Streamlit Community Cloud** (`share.streamlit.io`).

## Folder Structure

```text
deployment/
├── .streamlit/
│   └── config.toml          # Theme & upload settings
├── artifacts/               # Place exported .joblib files here
├── app.py                   # Streamlit web app (Single, Batch CSV, Insights)
├── preprocessing.py         # Exact feature engineering & encoding pipeline
├── export_artifacts.py      # Helper script to export models from Kaggle
├── requirements.txt         # Python dependencies for Streamlit Cloud
└── README.md                # Deployment guide
```

---

## Step 1: Export Model Artifacts from Kaggle (Fast — Skips 10-Hour Tuning)

Because the winning hyperparameters were already discovered in your notebook (`0.197855` LightGBM, `0.198986` XGBoost), you **do not** need to re-run the 25-iteration `RandomizedSearchCV`.

Upload `preprocessing.py` and `export_artifacts.py` into a **fresh Kaggle notebook** (with the competition dataset attached) and run one cell:

```python
from export_artifacts import quick_train_and_export

quick_train_and_export(
    raw_train_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv",
    raw_test_path="/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv",
    output_dir="/kaggle/working/deployment_artifacts",
    train_xgb=True,          # Set False if you only want LightGBM for smaller RAM/disk
    use_gpu_for_xgb=False,   # Set True if Kaggle GPU T4/P100 is enabled
)
```

This fits each final model **once** (instead of 75 CV runs) and exports:
- `preprocessing_artifacts.joblib`
- `best_lgbm.joblib`
- `best_xgb.joblib`

### Where to put the `.joblib` files?
- **If each file is `< 100 MB`:** Download them from Kaggle Output and place them directly in `deployment/artifacts/`.
- **If any file is `> 100 MB` (GitHub limit) or total memory is tight on Streamlit Cloud (~2.7 GB RAM limit):**
  1. Create a free public **Model** repository on Hugging Face (model file storage on HF Hub is free—unlike CPU Spaces).
  2. Upload the `.joblib` files there.
  3. On Streamlit Community Cloud (**App Settings → Secrets**), add:
     ```toml
     HF_REPO_ID = "your-hf-username/your-model-repo"
     ```
     `app.py` will automatically download and cache them at startup.

---

## Step 2: Test Locally

```bash
cd deployment
pip install -r requirements.txt
streamlit run app.py
```

---

## Step 3: Deploy for Free on Streamlit Community Cloud

1. Push this repository to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub (no credit card required).
3. Click **New app** and set:
   - **Repository:** `<your-username>/MLP_Project_T22026`
   - **Branch:** `main`
   - **Main file path:** `deployment/app.py`
4. Click **Deploy**.
