# Raw Dataset Validation Report

- **Generated:** 2026-12-18 07:15:56 UTC
- **Dataset File:** `D:/Advanced_ML_Project/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Source:** https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv
- **SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

## 1. Dataset Shape & Schema
- **Rows:** 7043
- **Columns:** 21
- **Missing Expected Columns:** None
- **Unexpected Columns:** None

## 2. Duplicate Records
- **Exact Duplicate Rows:** 0
- **Duplicate `customerID` Values:** 0

## 3. Target Distribution (`Churn`)
| Class | Count | Percentage (%) |
| --- | ---: | ---: |
| `No` | 5174 | 73.46% |
| `Yes` | 1869 | 26.54% |

## 4. `TotalCharges` Data Quality
- **Raw Dtype:** `object`
- **Explicit NaN/Null Values:** 0
- **Whitespace-Only String Values:** 11
- **Non-Numeric Entries After `pd.to_numeric(..., errors='coerce')`:** 11
- **Total Missing/Unusable Values After Numeric Coercion:** 11
- **`tenure` Values on Invalid `TotalCharges` Rows:** [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- **Valid Numeric Range:** min = `18.8`, median = `1397.475`, max = `8684.8`
- **Negative Values:** 0

## 5. Column-Level Schema, Data Types & Missing Values
| Column | Dtype | Nulls | Null (%) | Blank Strings | Unique Values |
| --- | --- | ---: | ---: | ---: | ---: |
| `customerID` | `object` | 0 | 0.00% | 0 | 7043 |
| `gender` | `object` | 0 | 0.00% | 0 | 2 |
| `SeniorCitizen` | `int64` | 0 | 0.00% | 0 | 2 |
| `Partner` | `object` | 0 | 0.00% | 0 | 2 |
| `Dependents` | `object` | 0 | 0.00% | 0 | 2 |
| `tenure` | `int64` | 0 | 0.00% | 0 | 73 |
| `PhoneService` | `object` | 0 | 0.00% | 0 | 2 |
| `MultipleLines` | `object` | 0 | 0.00% | 0 | 3 |
| `InternetService` | `object` | 0 | 0.00% | 0 | 3 |
| `OnlineSecurity` | `object` | 0 | 0.00% | 0 | 3 |
| `OnlineBackup` | `object` | 0 | 0.00% | 0 | 3 |
| `DeviceProtection` | `object` | 0 | 0.00% | 0 | 3 |
| `TechSupport` | `object` | 0 | 0.00% | 0 | 3 |
| `StreamingTV` | `object` | 0 | 0.00% | 0 | 3 |
| `StreamingMovies` | `object` | 0 | 0.00% | 0 | 3 |
| `Contract` | `object` | 0 | 0.00% | 0 | 3 |
| `PaperlessBilling` | `object` | 0 | 0.00% | 0 | 2 |
| `PaymentMethod` | `object` | 0 | 0.00% | 0 | 4 |
| `MonthlyCharges` | `float64` | 0 | 0.00% | 0 | 1585 |
| `TotalCharges` | `object` | 0 | 0.00% | 11 | 6531 |
| `Churn` | `object` | 0 | 0.00% | 0 | 2 |

## 6. Notes for Next Preprocessing Step
- Keep `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` unmodified.
- Perform a stratified train/test split (`80/20`, `random_state=42`) before any imputation or encoding.
- Convert `TotalCharges` to numeric and handle blank/missing values inside the leakage-free preprocessing pipeline (or deterministic type parsing prior to split with imputation fit strictly on training data).
