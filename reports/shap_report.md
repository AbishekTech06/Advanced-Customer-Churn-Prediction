# SHAP Explainability Report

- **Explained Classifier:** `XGBClassifier`
- **Training Samples Explained:** `1000`
- **Transformed & Selected Features:** `50`
- **Model Base Value (Expected Output):** `0.0076`

## 1. Top 10 Global Churn-Driving Features
| Rank | Feature | Mean |SHAP| Value |
| ---: | --- | ---: |
| 1 | `ContractDurationMonths` | 0.6549 |
| 2 | `tenure` | 0.3721 |
| 3 | `OnlineSecurity_No` | 0.2362 |
| 4 | `InternetService_Fiber optic` | 0.1949 |
| 5 | `TechSupport_No` | 0.1491 |
| 6 | `IsElectronicCheck` | 0.1337 |
| 7 | `MonthlyCharges` | 0.1124 |
| 8 | `AvgMonthlySpend` | 0.1058 |
| 9 | `Contract_Month-to-month` | 0.1007 |
| 10 | `PaperlessBilling_No` | 0.0879 |

## 2. Local Explainability: High-Risk Customer Case
- **Predicted Churn Probability:** `91.78%`
- **Customer Profile:** `{'tenure': 1, 'Contract': 'Month-to-month', 'InternetService': 'Fiber optic', 'PaymentMethod': 'Electronic check', 'MonthlyCharges': 74.2, 'TotalCharges': 74.2}`
- **Top Positive Contributions (Pushing Toward Churn):**
  - `tenure`: `+0.7095`
  - `ContractDurationMonths`: `+0.5544`
  - `OnlineSecurity_No`: `+0.1993`
  - `IsElectronicCheck`: `+0.1755`
  - `InternetService_Fiber optic`: `+0.1735`
- **Top Negative Contributions (Pushing Toward Retention):**
  - `AvgMonthlySpend`: `-0.0415`
  - `StreamingMovies_Yes`: `-0.0193`
  - `StreamingTV_Yes`: `-0.0165`
  - `MonthlyCharges`: `-0.0116`
  - `Contract_One year`: `-0.0053`

## 2. Local Explainability: Low-Risk Customer Case
- **Predicted Churn Probability:** `2.70%`
- **Customer Profile:** `{'tenure': 72, 'Contract': 'Two year', 'InternetService': 'No', 'PaymentMethod': 'Mailed check', 'MonthlyCharges': 20.7, 'TotalCharges': 1482.3}`
- **Top Positive Contributions (Pushing Toward Churn):**
  - `PaperlessBilling_No`: `+0.0355`
  - `BillingDelta`: `+0.0150`
  - `HasProtectionAddon`: `+0.0086`
  - `InternetService_DSL`: `+0.0054`
  - `PaperlessBilling_Yes`: `+0.0029`
- **Top Negative Contributions (Pushing Toward Retention):**
  - `ContractDurationMonths`: `-1.1856`
  - `tenure`: `-0.7921`
  - `OnlineSecurity_No`: `-0.3445`
  - `TechSupport_No`: `-0.2100`
  - `AvgMonthlySpend`: `-0.1939`

## 3. Generated SHAP Visualizations (`reports/figures/shap/`)
- `shap_summary_beeswarm.png`
- `shap_bar_global_importance.png`
- `shap_top10_features.png`
- `shap_local_high_risk_waterfall.png`
- `shap_local_low_risk_waterfall.png`
