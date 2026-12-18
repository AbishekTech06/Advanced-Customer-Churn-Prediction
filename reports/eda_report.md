# Exploratory Data Analysis (EDA) Report

**Scope:** Training Split Only (`data/processed/train.csv`, `n = 5,634` rows × `20` columns)  
**Anti-Leakage Policy:** All statistics, distributions, correlations, and plots in this report were computed strictly from the 80% stratified training set (`random_state=42`). The 20% held-out test set (`data/processed/test.csv`, `n = 1,409` rows) was not inspected during EDA.

---

## 1. Preprocessing & Splitting Summary
- **Identifier Removal:** `customerID` was separated for overlap verification (`0` overlapping IDs) and excluded from saved model features.
- **Target Encoding:** `Churn` converted to integer binary labels (`No` → `0`, `Yes` → `1`).
- **`TotalCharges` Cleaning:** Converted to `float64`. All `11` whitespace-only entries in the raw dataset corresponded to customers with `tenure == 0` and were deterministically set to `0.0` (zero cross-row statistics used, preventing any data leakage). Remaining missing values across `train.csv` and `test.csv`: `0`.
- **Stratified Split Verification:**
  - `train.csv`: **5,634** rows (`No`: `4,139` / `73.46%`, `Yes`: `1,495` / `26.54%`)
  - `test.csv`: **1,409** rows (`No`: `1,035` / `73.46%`, `Yes`: `374` / `26.54%`)

---

## 2. Target Distribution (`Churn`)
- Overall training churn rate is **26.54%** (`1,495` churned vs. `4,139` retained), indicating moderate class imbalance.
- Evaluation should prioritize **ROC-AUC**, **PR-AUC**, **F1-score**, **Precision**, and **Recall** rather than raw accuracy alone.
- Visualization: `reports/figures/01_churn_distribution.png`

---

## 3. Numerical Feature Distributions
Summary statistics across the training split (`n = 5,634`):

| Feature | Overall Mean (SD) | Overall Median [Min, Max] | Retained (`Churn=0`) Mean / Median | Churned (`Churn=1`) Mean / Median |
| --- | --- | --- | --- | --- |
| `tenure` (months) | 32.49 (24.57) | 29.00 [0.00, 72.00] | 37.59 / 38.00 | 18.36 / 10.00 |
| `MonthlyCharges` ($) | 64.93 (30.14) | 70.50 [18.40, 118.75] | 61.34 / 64.40 | 74.86 / 79.95 |
| `TotalCharges` ($) | 2,299.33 (2,279.20) | 1,394.92 [0.00, 8,684.80] | 2,564.72 / 1,686.15 | 1,564.59 / 740.30 |

Key numerical findings:
- **Early-tenure vulnerability:** Churned customers have a median tenure of **10.0 months** compared to **38.0 months** for retained customers.
- **Higher monthly bills among churners:** Median monthly charge for churned customers is **$79.95** vs. **$64.40** for retained customers.
- **Lower cumulative spend among churners:** Because churned customers depart early, their median `TotalCharges` (**$740.30**) is less than half that of retained customers (**$1,686.15**).
- Visualization: `reports/figures/02_numerical_distributions.png`

---

## 4. Key Categorical Drivers (`Contract`, `InternetService`, `PaymentMethod`)
Visualization: `reports/figures/03_contract_internet_payment_vs_churn.png`

| Feature | Category | Count (`n`) | Churned | Churn Rate (%) |
| --- | --- | ---: | ---: | ---: |
| `Contract` | Month-to-month | 3,102 | 1,326 | **42.75%** |
| `Contract` | One year | 1,173 | 130 | 11.08% |
| `Contract` | Two year | 1,359 | 39 | 2.87% |
| `InternetService` | Fiber optic | 2,483 | 1,045 | **42.09%** |
| `InternetService` | DSL | 1,937 | 362 | 18.69% |
| `InternetService` | No | 1,214 | 88 | 7.25% |
| `PaymentMethod` | Electronic check | 1,891 | 865 | **45.74%** |
| `PaymentMethod` | Mailed check | 1,286 | 248 | 19.28% |
| `PaymentMethod` | Bank transfer (automatic) | 1,244 | 201 | 16.16% |
| `PaymentMethod` | Credit card (automatic) | 1,213 | 181 | 14.92% |

---

## 5. Additional Categorical Feature Insights
Visualization: `reports/figures/04_categorical_churn_rates.png`

- **Security & Support Add-ons:** Customers *without* `OnlineSecurity` (`41.94%` churn, `n = 2,797`) or *without* `TechSupport` (`41.75%` churn, `n = 2,771`) churn at nearly triple the rate of subscribers who have `OnlineSecurity` (`14.42%`) or `TechSupport` (`15.16%`). Similar protective patterns appear for `OnlineBackup` (`21.59%` vs. `40.13%`) and `DeviceProtection` (`22.79%` vs. `38.96%`).
- **Demographics & Household:**
  - `SeniorCitizen = 1` exhibits **41.09%** churn (`n = 920`) vs. **23.70%** for non-seniors (`n = 4,714`).
  - Customers without a `Partner` (`32.77%` vs. `19.90%`) or without `Dependents` (`31.35%` vs. `15.19%`) churn at substantially higher rates.
  - `gender` shows virtually no separation (`26.63%` Female vs. `26.44%` Male).
- **Billing:** `PaperlessBilling = Yes` shows **33.80%** churn (`n = 3,331`) vs. **16.02%** (`n = 2,303`) for paper billing.
- **No-Internet Sub-population:** Across all internet-dependent add-ons, the `No internet service` segment (`n = 1,214`) uniformly has a **7.25%** churn rate.

---

## 6. Correlation Analysis (Training Set)
Visualization: `reports/figures/05_correlation_heatmap.png`

| Feature | `SeniorCitizen` | `tenure` | `MonthlyCharges` | `TotalCharges` | `Churn` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SeniorCitizen` | 1.0000 | 0.0170 | 0.2204 | 0.1023 | **0.1456** |
| `tenure` | 0.0170 | 1.0000 | 0.2567 | 0.8297 | **-0.3456** |
| `MonthlyCharges` | 0.2204 | 0.2567 | 1.0000 | 0.6541 | **0.1980** |
| `TotalCharges` | 0.1023 | 0.8297 | 0.6541 | 1.0000 | **-0.1938** |
| `Churn` | 0.1456 | -0.3456 | 0.1980 | -0.1938 | 1.0000 |

- `tenure` has the strongest linear negative correlation with `Churn` (`r = -0.3456`).
- `MonthlyCharges` correlates positively with `Churn` (`r = +0.1980`).
- `TotalCharges` is strongly collinear with `tenure` (`r = +0.8297`) and `MonthlyCharges` (`r = +0.6541`).

---

## 7. Implications for Feature Engineering & Modeling (Next Step)
1. **Domain Features (Leakage-Free Row-Wise Transforms):**
   - Total count of active add-on services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
   - Average effective monthly spend (`TotalCharges / max(tenure, 1)`), charge-to-tenure ratio, and billing difference (`TotalCharges - tenure * MonthlyCharges`).
   - Automatic vs. manual payment flag (`Electronic check` indicator) and `tenure` cohort buckets.
2. **Pipeline Safety:** All categorical encoders (`OneHotEncoder`), scalers (if used), and feature selectors (`SelectFromModel` / importance-based selection) will be encapsulated inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` and fit strictly inside `StratifiedKFold` training folds during `GridSearchCV`.
