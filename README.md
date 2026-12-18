# Advanced Customer Churn Prediction Using Explainable AI

An end-to-end, reproducible Python machine learning solution for customer churn classification with domain feature engineering, 4-method feature selection, Random Forest & XGBoost pipelines, `GridSearchCV` optimization under 5-fold `StratifiedKFold`, global and local SHAP explainability, Pickle deployment, and automated verification.

**GitHub Repository:** [https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git](https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git)  
**Maintainer:** `AbishekTech06`

---

## 1. Project Overview & Problem Statement
Customer acquisition costs significantly exceed customer retention costs in subscription telecommunications. This project predicts whether a customer will churn (`Churn = 1`) or remain (`Churn = 0`) while prioritizing:
- **Zero Data Leakage:** Stratified train/test splitting happens before any cross-row transformation; all imputers, scalers, encoders, and feature selectors fit strictly inside `StratifiedKFold` training folds.
- **Imbalance Awareness:** Evaluates models primarily on ROC-AUC, PR-AUC, Recall, and F1-score using class-weighted Random Forest and `scale_pos_weight`-adjusted XGBoost.
- **Actionable Explainability:** Explains both global churn drivers and individual customer risk factors via SHAP `TreeExplainer`.

---

## 2. Dataset Source
- **Dataset:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Public Source:** [Kaggle — `blastchar/telco-customer-churn`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Raw Volume:** `7,043` customer records × `21` columns (`26.54%` churn rate).
- See [data/README.md](data/README.md) and [reports/dataset_validation_report.md](reports/dataset_validation_report.md) for full schema and checksum details.

---

## 3. Project Architecture
See [docs/architecture.md](docs/architecture.md) for the complete Mermaid workflow diagram and anti-leakage boundary design.

```text
Raw CSV ─▶ Ingestion & Validation ─▶ Deterministic Cleaning & Stratified 80/20 Split
                                          ├─▶ train.csv (n=5,634): EDA, Feature Selection, 5-Fold Stratified CV & GridSearchCV
                                          └─▶ test.csv  (n=1,409): Locked until final evaluation of CV winner
                                                  └─▶ models/best_model.pkl ─▶ SHAP Explainability & Inference CLI
```

---

## 4. Data Preprocessing & EDA
- **Cleaning (`src/data/preprocess.py`):** Removed `customerID`, mapped `Churn` (`Yes`→`1`, `No`→`0`), coerced `TotalCharges` to `float64`, and deterministically assigned `0.0` to the `11` whitespace-only `TotalCharges` rows (`tenure == 0`).
- **Stratified Split (`80/20`, `random_state=42`):** `train.csv` (`5,634` rows, `26.54%` churn) and `test.csv` (`1,409` rows, `26.54%` churn) with `0` overlapping customer IDs.
- **Training-Only EDA (`notebooks/01_eda.ipynb`, [reports/eda_report.md](reports/eda_report.md)):** Revealed strong churn concentration among month-to-month contracts (`42.75%`), fiber optic subscribers (`42.09%`), electronic check users (`45.74%`), and customers lacking `OnlineSecurity` (`41.94%`) or `TechSupport` (`41.75%`).

---

## 5. Feature Engineering & Feature Selection
- **Feature Engineering (`src/features/feature_engineering.py`, [reports/feature_engineering_report.md](reports/feature_engineering_report.md)):** Added `AvgMonthlySpend`, `TenureGroup`, `ServiceCount`, `ContractDurationMonths`, `BillingDelta`, `IsElectronicCheck`, `IsAutoPay`, and `HasProtectionAddon` (`19` → `27` features). Naive `tenure * MonthlyCharges` (`r = 0.9996` with `TotalCharges`) was excluded to avoid redundancy.
- **Feature Selection (`src/features/feature_selection.py`, [reports/feature_selection_report.md](reports/feature_selection_report.md)):** Compared Mutual Information, Random Forest Importance, Permutation Importance (on an internal training validation split), and Pearson `|r|`. Inside `sklearn.pipeline.Pipeline`, `SelectFromModel(..., threshold="0.25*mean")` retains `50` informative features and drops `6` low-signal features inside each CV fold.

---

## 6. Model Development & Hyperparameter Optimization
- **Pipelines (`src/models/pipeline.py`):** Encapsulates `FeatureEngineer`, `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical), `SelectFromModel`, and the classifier (`RandomForestClassifier(class_weight="balanced")` or `XGBClassifier(scale_pos_weight=2.7686)`).
- **Tuning (`src/models/hyperparameter_tuning.py`):** `GridSearchCV` with 5-fold `StratifiedKFold(shuffle=True, random_state=42)` evaluated `48` Random Forest combinations and `32` XGBoost combinations (`refit="roc_auc"`):
  - **Best Random Forest Params:** `{'max_depth': 6, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 350}`
  - **Best XGBoost Params:** `{'colsample_bytree': 0.9, 'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 150, 'subsample': 0.8}`

---

## 7. Cross-Validation & Final Test Results
From [reports/model_comparison.md](reports/model_comparison.md):

### 5-Fold Stratified CV (Training Set `n = 5,634`, Mean ± Std)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Random Forest | 0.7904 ± 0.0127 | 0.6457 ± 0.0391 | 0.4682 ± 0.0162 | 0.5426 ± 0.0224 | 0.8288 ± 0.0112 | 0.6233 ± 0.0326 |
| Baseline XGBoost | 0.7618 ± 0.0096 | 0.5355 ± 0.0129 | 0.7719 ± 0.0306 | 0.6322 ± 0.0172 | 0.8462 ± 0.0111 | 0.6637 ± 0.0216 |
| Tuned Random Forest | 0.7512 ± 0.0124 | 0.5207 ± 0.0163 | 0.7933 ± 0.0289 | 0.6285 ± 0.0162 | 0.8470 ± 0.0108 | 0.6594 ± 0.0204 |
| **Tuned XGBoost (Selected)** | 0.7501 ± 0.0115 | 0.5188 ± 0.0145 | 0.8087 ± 0.0271 | 0.6320 ± 0.0158 | **0.8487 ± 0.0125** | **0.6642 ± 0.0229** |

### Final Held-Out Test Evaluation (`Tuned XGBoost`, `n = 1,409`)
- **Accuracy:** `0.7466` | **Precision:** `0.5144` | **Recall:** `0.8102` | **F1-Score:** `0.6293` | **ROC-AUC:** `0.8476` | **PR-AUC:** `0.6590`
- **Confusion Matrix:** `TN = 749`, `FP = 286`, `FN = 71`, `TP = 303`

---

## 8. SHAP Explainability
`src/explainability/shap_analysis.py` applies `shap.TreeExplainer` to the final `XGBClassifier` (`1,000` stratified training samples).  
**Top 10 Global Churn-Driving Features (Mean |SHAP|):**
1. `ContractDurationMonths` (`0.6549`)
2. `tenure` (`0.3721`)
3. `OnlineSecurity_No` (`0.2362`)
4. `InternetService_Fiber optic` (`0.1949`)
5. `TechSupport_No` (`0.1491`)
6. `IsElectronicCheck` (`0.1337`)
7. `MonthlyCharges` (`0.1124`)
8. `AvgMonthlySpend` (`0.1058`)
9. `Contract_Month-to-month` (`0.1007`)
10. `PaperlessBilling_No` (`0.0879`)

Plots and local waterfall explanations are saved in [reports/shap_report.md](reports/shap_report.md) and `reports/figures/shap/`.

---

## 9. Installation, Pipeline Execution, Inference & Testing
```powershell
cd D:\Advanced_ML_Project
C:\Users\Abish\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-cache-dir -r requirements.txt

# 1. Download and validate raw dataset
python scripts\download_dataset.py

# 2. Deterministic cleaning & stratified 80/20 split
python src\data\preprocess.py

# 3. Run Steps 4-9 (feature analysis, tuning, evaluation, Pickle export, SHAP)
python scripts\run_full_pipeline.py

# 4. Run lightweight standalone inference test
python scripts\inference_test.py

# 5. Run automated verification tests
pytest -v

# 6. Launch interactive Streamlit web dashboard locally
streamlit run app\app.py
```
Once launched, open `http://localhost:8501` in your browser.

---

## 10. Streamlit Community Cloud Deployment
1. Ensure the latest verified code, `models/best_model.pkl`, `models/model_metadata.json`, `reports/`, and `requirements.txt` are pushed to `https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git` (`main` branch).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account (`AbishekTech06`).
3. Click **New app** and configure:
   - **Repository:** `AbishekTech06/Advanced-Customer-Churn-Prediction`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
   - **Python version (Advanced settings):** `3.11`
4. Click **Deploy!** — Streamlit Cloud installs dependencies from `requirements.txt` and serves `app/app.py` directly.

---

## 11. Project Screenshots
All verified screenshots are stored in [reports/screenshots/](reports/screenshots/).

### Streamlit Dashboard Home & Customer Input Form
![Streamlit Dashboard Home](reports/screenshots/14_streamlit_dashboard_home.png)

### High-Risk vs. Low-Risk Predictions & Probability Gauge
![High-Risk Customer Prediction](reports/screenshots/16_streamlit_high_risk_prediction.png)
![Low-Risk Customer Prediction](reports/screenshots/17_streamlit_low_risk_prediction.png)

### Individual SHAP Waterfall & Global Feature Importance
![Individual SHAP Explanation](reports/screenshots/18_streamlit_individual_shap_explanation.png)
![Global SHAP Feature Importance](reports/screenshots/19_streamlit_global_feature_importance.png)

### Model Evaluation & Cross-Validation Results
![Model Evaluation Metrics](reports/screenshots/20_streamlit_model_evaluation_metrics.png)
![Random Forest vs XGBoost Comparison](reports/screenshots/06_rf_vs_xgboost_comparison.png)

---

## 12. Project Folder Structure
```text
Advanced_ML_Project/
├── .gitignore
├── README.md
├── requirements.txt
├── app/
│   └── app.py                # Interactive Streamlit dashboard with live SHAP explanations
├── configs/
│   └── config.yaml
├── data/
│   ├── README.md
│   ├── raw/                  # Local unmodified WA_Fn-UseC_-Telco-Customer-Churn.csv (gitignored)
│   └── processed/            # Local train.csv & test.csv (gitignored)
├── docs/
│   └── architecture.md
├── models/
│   ├── best_model.pkl        # Serialized winning pipeline (Tuned XGBoost)
│   └── model_metadata.json   # Model metrics, params, feature list & SHA-256
├── notebooks/
│   └── 01_eda.ipynb          # Executed training-only EDA notebook
├── reports/
│   ├── dataset_validation_report.md
│   ├── eda_report.md
│   ├── feature_engineering_report.md
│   ├── feature_selection_report.md
│   ├── feature_selection_summary.csv
│   ├── model_comparison.md
│   ├── shap_report.md
│   ├── shap_summary.json
│   ├── shap_top10_features.csv
│   ├── tuning_results.json
│   ├── tuning_results_rf.csv
│   ├── tuning_results_xgb.csv
│   ├── final_ml_report.md
│   ├── figures/              # EDA, feature selection, CV, test & SHAP plots
│   └── screenshots/          # Verified project output screenshots
├── scripts/
│   ├── download_dataset.py
│   ├── run_full_pipeline.py
│   └── inference_test.py
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── ingest.py
│   │   ├── validate.py
│   │   └── preprocess.py
│   ├── features/
│   │   ├── feature_engineering.py
│   │   └── feature_selection.py
│   ├── models/
│   │   ├── pipeline.py
│   │   ├── train.py
│   │   ├── hyperparameter_tuning.py
│   │   └── evaluate.py
│   └── explainability/
│       └── shap_analysis.py
└── tests/
    ├── test_preprocessing_and_eda.py
    ├── test_ml_pipeline.py
    └── test_streamlit_app.py
```

**Repository URL:** [https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git](https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git)
