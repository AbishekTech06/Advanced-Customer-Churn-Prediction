# Feature Selection Analysis Report (Training Data Only)

- **Total Transformed Features Evaluated:** 56
- **Selected Features (`SelectFromModel` threshold=`0.25*mean`):** 50
- **Rejected Features:** 6
- **Encoded Pairs with `|r| >= 0.90`:** 31

## 1. Top 15 Features by 4-Method Consensus
| Rank | Feature | Mutual Info | RF Importance | Permutation Imp. | |r| vs Churn | Consensus | Selected |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `Contract_Month-to-month` | 0.1020 | 0.1042 | 0.0119 | 0.4064 | 0.9976 | Yes |
| 2 | `ContractDurationMonths` | 0.1030 | 0.0712 | 0.0063 | 0.3950 | 0.7962 | Yes |
| 3 | `tenure` | 0.0597 | 0.0787 | 0.0077 | 0.3456 | 0.7089 | Yes |
| 4 | `InternetService_Fiber optic` | 0.0535 | 0.0383 | 0.0089 | 0.3127 | 0.6015 | Yes |
| 5 | `Contract_Two year` | 0.0638 | 0.0352 | 0.0035 | 0.3022 | 0.4998 | Yes |
| 6 | `OnlineSecurity_No` | 0.0733 | 0.0329 | 0.0013 | 0.3464 | 0.4981 | Yes |
| 7 | `TotalCharges` | 0.0397 | 0.0721 | 0.0027 | 0.1938 | 0.4446 | Yes |
| 8 | `MonthlyCharges` | 0.0499 | 0.0613 | 0.0016 | 0.1980 | 0.4232 | Yes |
| 9 | `TechSupport_No` | 0.0526 | 0.0362 | -0.0006 | 0.3391 | 0.4232 | Yes |
| 10 | `AvgMonthlySpend` | 0.0329 | 0.0610 | 0.0029 | 0.1973 | 0.4096 | Yes |
| 11 | `TenureGroup_0-12m` | 0.0477 | 0.0244 | 0.0019 | 0.3143 | 0.4077 | Yes |
| 12 | `TenureGroup_49-72m` | 0.0418 | 0.0160 | 0.0013 | 0.2562 | 0.3250 | Yes |
| 13 | `IsElectronicCheck` | 0.0395 | 0.0162 | -0.0004 | 0.3092 | 0.3249 | Yes |
| 14 | `PaymentMethod_Electronic check` | 0.0346 | 0.0145 | -0.0004 | 0.3092 | 0.3088 | Yes |
| 15 | `OnlineBackup_No` | 0.0298 | 0.0157 | 0.0001 | 0.2693 | 0.2777 | Yes |

## 2. Selected Features
`Contract_Month-to-month`, `ContractDurationMonths`, `tenure`, `InternetService_Fiber optic`, `Contract_Two year`, `OnlineSecurity_No`, `TotalCharges`, `MonthlyCharges`, `TechSupport_No`, `AvgMonthlySpend`, `TenureGroup_0-12m`, `TenureGroup_49-72m`, `IsElectronicCheck`, `PaymentMethod_Electronic check`, `OnlineBackup_No`, `DeviceProtection_No`, `OnlineSecurity_No internet service`, `TechSupport_No internet service`, `DeviceProtection_No internet service`, `OnlineBackup_No internet service`, `StreamingTV_No internet service`, `BillingDelta`, `IsAutoPay`, `PaperlessBilling_Yes`, `PaperlessBilling_No`, `HasProtectionAddon`, `Contract_One year`, `Dependents_Yes`, `InternetService_DSL`, `TechSupport_Yes`, `OnlineSecurity_Yes`, `StreamingTV_No`, `Dependents_No`, `SeniorCitizen`, `PaymentMethod_Credit card (automatic)`, `ServiceCount`, `Partner_Yes`, `StreamingMovies_No`, `Partner_No`, `PaymentMethod_Bank transfer (automatic)`, `MultipleLines_Yes`, `DeviceProtection_Yes`, `StreamingTV_Yes`, `StreamingMovies_Yes`, `TenureGroup_25-48m`, `PaymentMethod_Mailed check`, `OnlineBackup_Yes`, `MultipleLines_No`, `gender_Female`, `gender_Male`

## 3. Rejected Features (Below `0.25*mean` RF Importance Threshold)
`InternetService_No`, `StreamingMovies_No internet service`, `TenureGroup_13-24m`, `PhoneService_No`, `MultipleLines_No phone service`, `PhoneService_Yes`

## 4. High Pairwise Correlations (`|r| >= 0.90`)
- `MonthlyCharges` ↔ `AvgMonthlySpend`: `|r| = 0.9963` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `ContractDurationMonths` ↔ `Contract_Month-to-month`: `|r| = 0.9077` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `IsElectronicCheck` ↔ `PaymentMethod_Electronic check`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `gender_Female` ↔ `gender_Male`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `Partner_No` ↔ `Partner_Yes`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `Dependents_No` ↔ `Dependents_Yes`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `PhoneService_No` ↔ `PhoneService_Yes`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `PhoneService_No` ↔ `MultipleLines_No phone service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `PhoneService_Yes` ↔ `MultipleLines_No phone service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `OnlineSecurity_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `OnlineBackup_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `DeviceProtection_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `TechSupport_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `StreamingTV_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `InternetService_No` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineSecurity_No internet service` ↔ `OnlineBackup_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineSecurity_No internet service` ↔ `DeviceProtection_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineSecurity_No internet service` ↔ `TechSupport_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineSecurity_No internet service` ↔ `StreamingTV_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineSecurity_No internet service` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineBackup_No internet service` ↔ `DeviceProtection_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineBackup_No internet service` ↔ `TechSupport_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineBackup_No internet service` ↔ `StreamingTV_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `OnlineBackup_No internet service` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `DeviceProtection_No internet service` ↔ `TechSupport_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `DeviceProtection_No internet service` ↔ `StreamingTV_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `DeviceProtection_No internet service` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `TechSupport_No internet service` ↔ `StreamingTV_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `TechSupport_No internet service` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `StreamingTV_No internet service` ↔ `StreamingMovies_No internet service`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)
- `PaperlessBilling_No` ↔ `PaperlessBilling_Yes`: `|r| = 1.0000` (e.g., redundant `No internet service` / `No phone service` dummy levels)

## 5. Pipeline Integration Note
- In model training and `GridSearchCV`, `SelectFromModel` is placed inside the scikit-learn `Pipeline` so feature selection thresholds and masks are re-learned strictly within each `StratifiedKFold` training fold (zero leakage).
