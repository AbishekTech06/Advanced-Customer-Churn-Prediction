# Feature Engineering Report (Training Set Only)

- **Training Samples:** 5634
- **Original Feature Count:** 19
- **Post-Engineering Feature Count:** 27 (+8 engineered features)

## 1. Engineered Features & Rationale
| Feature | Description |
| --- | --- |
| `AvgMonthlySpend` | Effective historical monthly expenditure: TotalCharges / tenure when tenure > 0, otherwise MonthlyCharges. |
| `TenureGroup` | Customer lifecycle cohort ('0-12m', '13-24m', '25-48m', '49-72m') capturing non-linear early-tenure churn risk. |
| `ServiceCount` | Total count of active subscribed services ('Yes' across Phone, MultipleLines, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies). |
| `ContractDurationMonths` | Ordinal contract commitment length in months (Month-to-month=1, One year=12, Two year=24). |
| `BillingDelta` | TotalCharges minus (tenure * MonthlyCharges), capturing price changes or promotional expiry without introducing near-1.0 collinearity with TotalCharges. |
| `IsElectronicCheck` | Binary payment behavior flag (1 if PaymentMethod == 'Electronic check', else 0). |
| `IsAutoPay` | Binary automatic payment indicator (1 if PaymentMethod uses automatic bank transfer or credit card). |
| `HasProtectionAddon` | Binary indicator equal to 1 if the customer subscribes to OnlineSecurity or TechSupport. |

## 2. Numerical Engineered Feature Statistics & Correlation with `Churn`
| Feature | Mean | Std | Min | Median | Max | Pearson `r` vs Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AvgMonthlySpend` | 64.938 | 30.225 | 13.829 | 70.589 | 121.400 | +0.1973 |
| `ServiceCount` | 3.383 | 2.071 | 0.000 | 3.000 | 8.000 | -0.0626 |
| `ContractDurationMonths` | 8.838 | 9.559 | 1.000 | 1.000 | 24.000 | -0.3950 |
| `BillingDelta` | 0.038 | 67.447 | -370.850 | 0.000 | 373.250 | +0.0040 |
| `IsElectronicCheck` | 0.336 | 0.472 | 0.000 | 0.000 | 1.000 | +0.3092 |
| `IsAutoPay` | 0.436 | 0.496 | 0.000 | 0.000 | 1.000 | -0.2189 |
| `HasProtectionAddon` | 0.424 | 0.494 | 0.000 | 0.000 | 1.000 | -0.1840 |

## 3. `TenureGroup` Churn Breakdown
| TenureGroup | Count | Churn Rate (%) |
| --- | ---: | ---: |
| `0-12m` | 1737 | 47.32% |
| `13-24m` | 818 | 28.61% |
| `25-48m` | 1290 | 20.23% |
| `49-72m` | 1789 | 9.95% |

## 4. Redundancy & Collinearity Verification
- Correlation between raw `TotalCharges` and naive `tenure * MonthlyCharges`: **`r = 0.9996`**.
- Because naive `tenure * MonthlyCharges` is nearly identical to `TotalCharges`, we excluded it and engineered `BillingDelta = TotalCharges - (tenure * MonthlyCharges)` instead.
- Numerical feature pairs with `|r| >= 0.90` after engineering: **[('MonthlyCharges', 'AvgMonthlySpend', 0.9963)]**.
