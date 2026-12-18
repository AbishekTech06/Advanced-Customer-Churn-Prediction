# Model Comparison & Final Evaluation Report

**Validation Protocol:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executed strictly on `data/processed/train.csv` (`n = 5,634`).  
**Anti-Leakage Guarantee:** All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and feature selection (`SelectFromModel`) were fit exclusively inside each CV training fold. The 20% held-out test set (`n = 1,409`) was evaluated **only once** after final model selection.

## 1. 5-Fold Stratified Cross-Validation Results (Mean ± Std)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Random Forest | 0.7904 ± 0.0127 | 0.6457 ± 0.0391 | 0.4682 ± 0.0162 | 0.5426 ± 0.0224 | 0.8288 ± 0.0112 | 0.6233 ± 0.0326 |
| Baseline XGBoost | 0.7618 ± 0.0096 | 0.5355 ± 0.0129 | 0.7719 ± 0.0306 | 0.6322 ± 0.0172 | 0.8462 ± 0.0111 | 0.6637 ± 0.0216 |
| Tuned Random Forest | 0.7512 ± 0.0124 | 0.5207 ± 0.0163 | 0.7933 ± 0.0289 | 0.6285 ± 0.0162 | 0.8470 ± 0.0108 | 0.6594 ± 0.0204 |
| **Tuned XGBoost** (Selected) | 0.7501 ± 0.0115 | 0.5188 ± 0.0145 | 0.8087 ± 0.0271 | 0.6320 ± 0.0158 | 0.8487 ± 0.0125 | 0.6642 ± 0.0229 |

## 2. Best Hyperparameters (`GridSearchCV`)
- **Tuned Random Forest** (`48` combinations evaluated): `{'max_depth': 6, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 350}`
- **Tuned XGBoost** (`32` combinations evaluated): `{'colsample_bytree': 0.9, 'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 150, 'subsample': 0.8}`

## 3. Selected Model & Held-Out Test Evaluation (`Tuned XGBoost`)
- **Selection Criterion:** Highest 5-fold CV ROC-AUC (`0.8487 ± 0.0125`).
- **Selected Transformed Features Entering Classifier:** 50

| Metric | Held-Out Test Score (`n = 1,409`) |
| --- | ---: |
| Accuracy | 0.7466 |
| Precision | 0.5144 |
| Recall | 0.8102 |
| F1-Score | 0.6293 |
| ROC-AUC | 0.8476 |
| PR-AUC | 0.6590 |

### Test Set Confusion Matrix
```text
[[TN=749, FP=286],
 [FN=71, TP=303]]
```

### Test Set Classification Report
```text
precision    recall  f1-score   support

No Churn (0)     0.9134    0.7237    0.8075      1035
   Churn (1)     0.5144    0.8102    0.6293       374

    accuracy                         0.7466      1409
   macro avg     0.7139    0.7669    0.7184      1409
weighted avg     0.8075    0.7466    0.7602      1409
```

## 4. Generated Visualizations
- `reports/figures/07_cv_model_comparison.png`
- `reports/figures/08_cv_roc_and_pr_curves.png`
- `reports/figures/09_cv_confusion_matrices.png`
- `reports/figures/10_final_test_evaluation.png`
