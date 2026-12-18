# System Architecture — Advanced Customer Churn Prediction Using Explainable AI

## 1. Architectural Overview
The project follows a modular, production-oriented ML architecture designed to enforce **reproducibility** (`random_state=42`) and **zero data leakage** from raw ingestion through SHAP explainability and serialized Pickle inference.

```mermaid
flowchart TD
    A["Raw Dataset<br/>data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"] --> B["Ingestion & Validation<br/>src/data/ingest.py & validate.py"]
    B --> C["Deterministic Cleaning & Stratified 80/20 Split<br/>src/data/preprocess.py"]
    C --> D["Training Split (80%, n=5634)<br/>data/processed/train.csv"]
    C --> E["Held-Out Test Split (20%, n=1409)<br/>data/processed/test.csv (Locked Until Final Eval)"]

    D --> F["Training-Only EDA<br/>notebooks/01_eda.ipynb"]
    D --> G["4-Method Feature Selection Analysis<br/>src/features/feature_selection.py"]

    D --> H["5-Fold StratifiedKFold CV + GridSearchCV<br/>src/models/pipeline.py & hyperparameter_tuning.py"]
    subgraph Pipeline ["Leakage-Free sklearn Pipeline (Fit Inside Each CV Fold)"]
        P1["1. FeatureEngineer<br/>(Row-wise deterministic transforms)"] --> P2["2. ColumnTransformer<br/>(Median/Mode Impute, StandardScaler, OneHotEncoder)"]
        P2 --> P3["3. SelectFromModel<br/>(RF Importance threshold=0.25*mean)"]
        P3 --> P4["4. Classifier<br/>(Balanced Random Forest or XGBoost)"]
    end
    H --> Pipeline
    Pipeline --> I["CV Model Selection (Highest 5-Fold CV ROC-AUC)<br/>src/models/evaluate.py"]
    I --> J["One-Time Final Evaluation on Held-Out Test Set"]
    E --> J

    I --> K["Pickle Model & Metadata Export<br/>models/best_model.pkl & model_metadata.json"]
    K --> L["SHAP Global & Local Explainability<br/>src/explainability/shap_analysis.py"]
    K --> M["Lightweight Inference Verification<br/>scripts/inference_test.py"]
```

---

## 2. Anti-Leakage Boundaries
1. **Split Before Learning:** `train_test_split(..., test_size=0.20, stratify=Churn, random_state=42)` executes before any cross-row statistic (median, mode, scaling, encoding, feature selection, or class weight) is computed.
2. **Row-Wise Deterministic Preprocessing:** `clean_raw_dataframe` and `FeatureEngineer` operate strictly per individual customer row (`AvgMonthlySpend`, `TenureGroup`, `ServiceCount`, `ContractDurationMonths`, `BillingDelta`, `IsElectronicCheck`, `IsAutoPay`, `HasProtectionAddon`).
3. **In-Fold Fitting:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `SelectFromModel` reside inside `sklearn.pipeline.Pipeline` so `GridSearchCV` re-fits them strictly on each `StratifiedKFold` training fold.
4. **Locked Test Holdout:** Model comparison and hyperparameter selection use training CV metrics exclusively; `test.csv` is touched only once after selecting the final winning model.

---

## 3. Module Responsibilities
| Component | Path | Responsibility |
| --- | --- | --- |
| Configuration | `src/config.py`, `configs/config.yaml` | Centralized paths, random seeds, CV & modeling parameters |
| Ingestion & Validation | `src/data/ingest.py`, `src/data/validate.py` | Safe raw download, SHA-256 verification, schema/quality report |
| Preprocessing & Split | `src/data/preprocess.py` | Identifier removal, target encoding, `TotalCharges` cleaning, 80/20 split |
| Feature Engineering | `src/features/feature_engineering.py` | Custom `FeatureEngineer` transformer & redundancy analysis |
| Feature Selection | `src/features/feature_selection.py` | MI, RF Importance, Permutation Importance, Correlation comparison & `SelectFromModel` |
| Modeling Pipeline | `src/models/pipeline.py` | Unified `Pipeline` assembly & class imbalance handling |
| Baseline & Tuning | `src/models/train.py`, `src/models/hyperparameter_tuning.py` | 5-fold CV baselines & `GridSearchCV` optimization |
| Evaluation & Export | `src/models/evaluate.py` | CV comparison, final test evaluation, figures, `best_model.pkl` export |
| Explainability | `src/explainability/shap_analysis.py` | `TreeExplainer` global beeswarm/bar/top-10 & local waterfall explanations |
| Inference CLI | `scripts/inference_test.py` | Independent Pickle deserialization & synthetic customer prediction check |
