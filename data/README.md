# Dataset Documentation

## Selected Public Dataset
- **Name:** Telco Customer Churn (IBM Sample Data Sets)
- **File Name:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Primary Public Source:** [Kaggle — Telco Customer Churn (`blastchar/telco-customer-churn`)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Origin:** IBM Watson Analytics sample customer churn dataset, widely published for churn classification benchmarks.

## Dataset Overview
- **Task:** Binary classification (`Churn`: `Yes` / `No`)
- **Size:** 7,043 customer records, 21 columns
- **Expected Feature Groups:**
  - **Identifier:** `customerID` (to be excluded from model features to avoid spurious memorization)
  - **Demographics:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - **Subscribed Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  - **Account & Billing:** `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  - **Target Variable:** `Churn`

## Storage Convention
- **`data/raw/`**: Store the unmodified `WA_Fn-UseC_-Telco-Customer-Churn.csv` file here. Never overwrite raw data.
- **`data/processed/`**: Store strictly separated post-split outputs (e.g., `train.csv` and `test.csv`) created *after* the stratified train/test split.

## Data Leakage Prevention Policy
1. Perform a **stratified train/test split** (`80/20`, `random_state=42`) before any imputation, scaling, encoding, resampling, or feature selection.
2. Fit all preprocessing transformers (`SimpleImputer`, encoders, scalers, feature selectors) inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` strictly on training folds during `StratifiedKFold` cross-validation and `GridSearchCV`.
3. Keep the held-out test set completely untouched until final model evaluation.
