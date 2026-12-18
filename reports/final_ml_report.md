# Final Machine Learning Report — Advanced Customer Churn Prediction Using Explainable AI

**Repository:** [https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git](https://github.com/AbishekTech06/Advanced-Customer-Churn-Prediction.git)  
**Author / GitHub:** `AbishekTech06`  
**Selected Best Model:** `Tuned XGBoost` (`XGBClassifier`)  
**Reproducibility Seed:** `random_state = 42`

---

## 1. Executive Summary
This report consolidates the end-to-end development, leakage-free validation, final evaluation, SHAP explainability, and deployment packaging for predicting telecom customer churn on the IBM Telco Customer Churn dataset (`7,043` rows, `21` raw columns). Using 5-fold `StratifiedKFold` cross-validation and `GridSearchCV` strictly on the 80% training split (`n = 5,634`), **Tuned XGBoost** achieved the highest 5-fold CV ROC-AUC (`0.8487 ± 0.0125`) and PR-AUC (`0.6642 ± 0.0229`). Evaluated once on the locked 20% held-out test set (`n = 1,409`), it achieved **ROC-AUC = 0.8476**, **Recall = 0.8102**, **F1-Score = 0.6293**, **Precision = 0.5144**, **Accuracy = 0.7466**, and **PR-AUC = 0.6590**.

---

## 2. Dataset & Leakage-Free Preprocessing
- **Source:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`).
- **Validation Findings:** `0` exact duplicates, `0` duplicate `customerID` values, `11` whitespace-only `TotalCharges` entries (all corresponding to `tenure == 0`).
- **Deterministic Row-Wise Cleaning (`src/data/preprocess.py`):**
  - Removed `customerID` from model features.
  - Encoded `Churn` (`No` → `0`, `Yes` → `1`).
  - Converted `TotalCharges` to `float64` and set the `11` `tenure == 0` blank records to `0.0`.
- **Stratified Split (`80/20`, `random_state=42`):**
  - `data/processed/train.csv`: `5,634` rows (`26.54%` churn)
  - `data/processed/test.csv`: `1,409` rows (`26.54%` churn)
  - `0` overlapping customer IDs.

---

## 3. Feature Engineering & Feature Selection
- **Engineered Features (`src/features/feature_engineering.py`):** Added 8 row-wise features (`AvgMonthlySpend`, `TenureGroup`, `ServiceCount`, `ContractDurationMonths`, `BillingDelta`, `IsElectronicCheck`, `IsAutoPay`, `HasProtectionAddon`), expanding 19 raw features to 27. Naive `tenure * MonthlyCharges` (`r = 0.9996` with `TotalCharges`) was excluded in favor of `BillingDelta`.
- **4-Method Feature Selection (`src/features/feature_selection.py`):** Evaluated 56 post-encoding features on training data using Mutual Information, Random Forest Importance, Permutation Importance, and Pearson `|r|`. Inside CV pipelines, `SelectFromModel(..., threshold="0.25*mean")` dynamically selects informative features (`50` selected, `6` low-signal features rejected) strictly within each training fold.

---

## 4. Model Development, Tuning & Cross-Validation Results
Both **Random Forest** (`class_weight="balanced"`) and **XGBoost** (`scale_pos_weight = 2.7686` computed from `y_train`) were evaluated inside `sklearn.pipeline.Pipeline` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Random Forest | 0.7904 ± 0.0127 | 0.6457 ± 0.0391 | 0.4682 ± 0.0162 | 0.5426 ± 0.0224 | 0.8288 ± 0.0112 | 0.6233 ± 0.0326 |
| Baseline XGBoost | 0.7618 ± 0.0096 | 0.5355 ± 0.0129 | 0.7719 ± 0.0306 | 0.6322 ± 0.0172 | 0.8462 ± 0.0111 | 0.6637 ± 0.0216 |
| Tuned Random Forest (`48` grid fits) | 0.7512 ± 0.0124 | 0.5207 ± 0.0163 | 0.7933 ± 0.0289 | 0.6285 ± 0.0162 | 0.8470 ± 0.0108 | 0.6594 ± 0.0204 |
| **Tuned XGBoost** (`32` grid fits, **Selected**) | 0.7501 ± 0.0115 | 0.5188 ± 0.0145 | 0.8087 ± 0.0271 | 0.6320 ± 0.0158 | **0.8487 ± 0.0125** | **0.6642 ± 0.0229** |

- **Best Tuned Random Forest Params:** `{'max_depth': 6, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 350}`
- **Best Tuned XGBoost Params:** `{'colsample_bytree': 0.9, 'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 150, 'subsample': 0.8}`

---

## 5. Final Held-Out Test Evaluation (`Tuned XGBoost`, `n = 1,409`)
- **Accuracy:** `0.7466` | **Precision:** `0.5144` | **Recall:** `0.8102` | **F1-Score:** `0.6293` | **ROC-AUC:** `0.8476` | **PR-AUC:** `0.6590`
- **Confusion Matrix:** `TN = 749`, `FP = 286`, `FN = 71`, `TP = 303` (correctly identifies `303 / 374` = `81.02%` of churning customers).

---

## 6. SHAP Explainability Findings (`reports/figures/shap/`)
Using `shap.TreeExplainer` on the final `XGBClassifier` (`1,000` stratified training samples, `50` selected features):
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

Local waterfall explanations show high-risk predictions (e.g., `91.78%` churn probability) are driven primarily by `1`-month tenure (`+0.7095`), month-to-month contract duration (`+0.5544`), missing `OnlineSecurity` (`+0.1993`), `Electronic check` (`+0.1755`), and `Fiber optic` (`+0.1735`), whereas low-risk customers (`2.70%`) are strongly retained by two-year contract commitments (`-1.1856`) and long tenure (`-0.7921`).

---

## 7. Deployment Artifacts, Inference & Quality Verification
- **Serialized Pipeline:** `models/best_model.pkl` (SHA-256: `801ddcf9a9d4ee285a66e622e7dc450330cf0825659d67e88822e6c78c265123`)
- **Metadata:** `models/model_metadata.json` (zero customer PII or test records)
- **Inference Test (`scripts/inference_test.py`):**
  - `Sample_High_Risk_MonthToMonth_Fiber`: `Churn` (`prob = 0.9224`, `HIGH RISK`)
  - `Sample_New_Customer_ZeroTenure_BlankTotal`: `No Churn` (`prob = 0.1950`, `LOW RISK`)
  - `Sample_Low_Risk_TwoYear_AutoPay`: `No Churn` (`prob = 0.0534`, `LOW RISK`)
- **Automated Test Suite (`pytest -v`):** `11 passed in 20.23s` (covering raw data integrity, split stratification, zero customer overlap, zero leakage, Pickle round-trip, inference, reports/figures existence, and secret scanning).
