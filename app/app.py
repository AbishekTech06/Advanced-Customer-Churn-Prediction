"""Streamlit web application for Customer Churn Prediction & SHAP Explainability."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.shap_analysis import _extract_positive_shap
from src.models.pipeline import get_selected_feature_names, transform_to_classifier_input

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TUNING_PATH = PROJECT_ROOT / "reports" / "tuning_results.json"
SHAP_TOP10_PATH = PROJECT_ROOT / "reports" / "shap_top10_features.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SHAP_FIGURES_DIR = FIGURES_DIR / "shap"

PRESETS: dict[str, dict[str, Any]] = {
    "High-Risk Customer (Month-to-Month Fiber)": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 99.65,
        "TotalCharges": 199.30,
    },
    "Medium-Risk Customer (1-Year DSL)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 14,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 55.40,
        "TotalCharges": 775.60,
    },
    "Low-Risk Customer (2-Year AutoPay)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.40,
        "TotalCharges": 4377.60,
    },
}

ALLOWED_VALUES: dict[str, tuple[Any, ...]] = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": (0, 1),
    "Partner": ("Yes", "No"),
    "Dependents": ("Yes", "No"),
    "PhoneService": ("Yes", "No"),
    "MultipleLines": ("Yes", "No", "No phone service"),
    "InternetService": ("Fiber optic", "DSL", "No"),
    "OnlineSecurity": ("Yes", "No", "No internet service"),
    "OnlineBackup": ("Yes", "No", "No internet service"),
    "DeviceProtection": ("Yes", "No", "No internet service"),
    "TechSupport": ("Yes", "No", "No internet service"),
    "StreamingTV": ("Yes", "No", "No internet service"),
    "StreamingMovies": ("Yes", "No", "No internet service"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": ("Yes", "No"),
    "PaymentMethod": (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
}


@st.cache_resource(show_spinner=False)
def load_model_and_explainer() -> tuple[Any, shap.TreeExplainer]:
    """Load verified Pickle pipeline and initialize SHAP TreeExplainer."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
    with MODEL_PATH.open("rb") as fh:
        pipeline = pickle.load(fh)
    classifier = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)
    return pipeline, explainer


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict[str, Any]:
    """Load a JSON metadata or tuning report artifact."""
    path = Path(path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_top10_shap() -> pd.DataFrame:
    """Load precomputed Top 10 global SHAP importance table."""
    if not SHAP_TOP10_PATH.exists():
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    return pd.read_csv(SHAP_TOP10_PATH)


def classify_risk_tier(probability: float) -> tuple[str, str, str]:
    """Return (risk_label, hex_color, action_guidance) for churn probability."""
    if probability >= 0.65:
        return (
            "HIGH RISK",
            "#dc2626",
            "Immediate retention outreach recommended (e.g., annual contract incentive or security/support bundle).",
        )
    if probability >= 0.35:
        return (
            "MEDIUM RISK",
            "#d97706",
            "Proactive engagement advised (monitor usage, encourage auto-pay, or offer value-add check-in).",
        )
    return (
        "LOW RISK",
        "#16a34a",
        "Low near-term churn likelihood; maintain standard customer experience and loyalty touchpoints.",
    )


def validate_customer_input(payload: dict[str, Any], expected_columns: list[str]) -> pd.DataFrame:
    """Validate customer inputs strictly and return a single-row DataFrame without PII."""
    errors: list[str] = []

    missing_cols = [c for c in expected_columns if c not in payload]
    if missing_cols:
        raise ValueError(f"Missing required input fields: {missing_cols}")

    for col, allowed in ALLOWED_VALUES.items():
        if payload[col] not in allowed:
            errors.append(f"Invalid value for '{col}': {payload[col]!r}. Expected one of {allowed}.")

    try:
        tenure = int(payload["tenure"])
        if not (0 <= tenure <= 120):
            errors.append("Tenure must be between 0 and 120 months.")
    except (TypeError, ValueError):
        errors.append("Tenure must be a valid integer.")
        tenure = 0

    try:
        monthly = float(payload["MonthlyCharges"])
        if not np.isfinite(monthly) or monthly <= 0 or monthly > 500:
            errors.append("MonthlyCharges must be a finite number between $0.01 and $500.00.")
    except (TypeError, ValueError):
        errors.append("MonthlyCharges must be a valid number.")
        monthly = 0.0

    try:
        total_raw = payload["TotalCharges"]
        if isinstance(total_raw, str) and total_raw.strip() == "":
            total = 0.0 if tenure == 0 else np.nan
        else:
            total = float(total_raw)
        if not np.isfinite(total) or total < 0 or total > 50000:
            errors.append("TotalCharges must be a finite non-negative number (<= $50,000).")
    except (TypeError, ValueError):
        errors.append("TotalCharges must be a valid numeric amount.")

    if errors:
        raise ValueError(" ".join(errors))

    sanitized = {col: payload[col] for col in expected_columns}
    sanitized["tenure"] = int(payload["tenure"])
    sanitized["SeniorCitizen"] = int(payload["SeniorCitizen"])
    sanitized["MonthlyCharges"] = float(payload["MonthlyCharges"])
    if isinstance(payload["TotalCharges"], str) and payload["TotalCharges"].strip() == "":
        sanitized["TotalCharges"] = 0.0 if sanitized["tenure"] == 0 else float("nan")
    else:
        sanitized["TotalCharges"] = float(payload["TotalCharges"])

    return pd.DataFrame([sanitized], columns=expected_columns)


def predict_with_local_shap(
    pipeline: Any,
    explainer: shap.TreeExplainer,
    input_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run churn probability prediction and compute local SHAP explanation."""
    proba = float(pipeline.predict_proba(input_df)[0, 1])
    pred_class = int(proba >= 0.5)

    X_trans = transform_to_classifier_input(pipeline, input_df)
    feature_names = get_selected_feature_names(pipeline)

    raw_sv = explainer.shap_values(X_trans)
    sv_pos, base_val = _extract_positive_shap(raw_sv, explainer.expected_value)
    sv_row = sv_pos[0]

    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "transformed_value": np.round(X_trans.iloc[0].values, 3),
            "shap_value": np.round(sv_row, 4),
        }
    )
    pos_df = contrib_df[contrib_df["shap_value"] > 0].sort_values("shap_value", ascending=False).head(5)
    neg_df = contrib_df[contrib_df["shap_value"] < 0].sort_values("shap_value", ascending=True).head(5)

    return {
        "probability": proba,
        "predicted_class": pred_class,
        "predicted_label": "Churn" if pred_class == 1 else "No Churn",
        "base_value": base_val,
        "shap_values": sv_row,
        "X_trans_row": X_trans.iloc[0],
        "feature_names": feature_names,
        "top_positive": pos_df,
        "top_negative": neg_df,
    }


def render_probability_gauge(probability: float, risk_label: str, risk_color: str) -> plt.Figure:
    """Create a horizontal churn probability bar with risk threshold markers."""
    fig, ax = plt.subplots(figsize=(7.5, 2.0))
    ax.axvspan(0.0, 0.35, color="#dcfce7", alpha=0.85, label="Low (<35%)")
    ax.axvspan(0.35, 0.65, color="#fef3c7", alpha=0.85, label="Medium (35-65%)")
    ax.axvspan(0.65, 1.0, color="#fee2e2", alpha=0.85, label="High (>=65%)")

    ax.barh([0], [probability], height=0.42, color=risk_color, edgecolor="#0f172a", linewidth=1.1, zorder=3)
    ax.axvline(0.35, color="#64748b", linestyle="--", linewidth=1.0, zorder=4)
    ax.axvline(0.65, color="#64748b", linestyle="--", linewidth=1.0, zorder=4)
    ax.axvline(0.50, color="#0f172a", linestyle=":", linewidth=1.2, zorder=4)

    if probability >= 0.60:
        text_x = probability - 0.02
        ha = "right"
        text_color = "#ffffff"
    else:
        text_x = probability + 0.02
        ha = "left"
        text_color = "#0f172a"

    ax.text(
        text_x,
        0,
        f"{probability:.1%} ({risk_label})",
        va="center",
        ha=ha,
        fontsize=10.5,
        fontweight="bold",
        color=text_color,
        zorder=5,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.25, 0.35, 0.50, 0.65, 0.85, 1.0])
    ax.set_xticklabels(["0%", "25%", "35%", "50%", "65%", "85%", "100%"], fontsize=8.5)
    ax.set_title("Churn Probability & Risk Zone", fontsize=11, fontweight="bold", pad=6)
    ax.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True)
    fig.tight_layout()
    return fig


def render_local_waterfall(result: dict[str, Any]) -> plt.Figure:
    """Create a SHAP waterfall plot for a single customer prediction."""
    exp = shap.Explanation(
        values=np.asarray(result["shap_values"], dtype=float),
        base_values=float(result["base_value"]),
        data=np.round(np.asarray(result["X_trans_row"].values, dtype=float), 3),
        feature_names=result["feature_names"],
    )
    plt.figure(figsize=(8.8, 5.2))
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title("Individual Customer SHAP Waterfall Explanation", fontsize=11.5, fontweight="bold", pad=10)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def apply_preset(preset_name: str) -> None:
    """Copy a sample preset into Streamlit session state widget keys."""
    if preset_name not in PRESETS:
        return
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"inp_{key}"] = val


def inject_custom_css() -> None:
    """Apply clean dashboard styling."""
    st.markdown(
        """
        <style>
        .hero-banner {
            background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 100%);
            color: #f8fafc;
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .hero-banner h1 { margin: 0; font-size: 1.65rem; }
        .hero-banner p { margin: 0.35rem 0 0; color: #cbd5e1; font-size: 0.95rem; }
        .risk-badge {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            color: #ffffff;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.03em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit Customer Churn Prediction & Explainable AI dashboard."""
    st.set_page_config(
        page_title="Customer Churn Prediction | Explainable AI",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        pipeline, explainer = load_model_and_explainer()
        metadata = load_json_artifact(str(METADATA_PATH))
        tuning_data = load_json_artifact(str(TUNING_PATH))
        top10_shap_df = load_top10_shap()
    except Exception as exc:
        st.error(f"Failed to load verified model artifacts: {exc}")
        st.stop()

    expected_cols: list[str] = metadata.get("raw_input_columns", list(PRESETS["High-Risk Customer (Month-to-Month Fiber)"].keys()))

    if "inp_tenure" not in st.session_state:
        apply_preset("High-Risk Customer (Month-to-Month Fiber)")

    st.markdown(
        """
        <div class="hero-banner">
            <h1>Customer Churn Prediction Using Explainable AI</h1>
            <p>Interactive churn risk scoring powered by Tuned XGBoost &amp; SHAP TreeExplainer (No customer PII collected or stored).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Model Profile")
        st.markdown(f"**Selected Model:** `{metadata.get('selected_model_label', 'Tuned XGBoost')}`")
        cv_auc = metadata.get("cv_metrics", {}).get("roc_auc", {})
        test_metrics = metadata.get("final_test_metrics", {})
        st.metric("5-Fold CV ROC-AUC", f"{cv_auc.get('mean', 0):.4f}", f"± {cv_auc.get('std', 0):.4f}")
        st.metric("Held-Out Test ROC-AUC", f"{test_metrics.get('roc_auc', 0):.4f}")
        st.metric("Held-Out Test Recall", f"{test_metrics.get('recall', 0):.2%}")

        st.divider()
        st.header("Quick Sample Presets")
        selected_preset = st.selectbox(
            "Load a sample customer profile:",
            options=list(PRESETS.keys()),
            index=0,
        )
        if st.button("Load Preset into Form", use_container_width=True):
            apply_preset(selected_preset)
            st.rerun()

        st.divider()
        st.caption(
            "Privacy Notice: Only anonymized service, contract, and billing fields are used. "
            "No personal identifiers are accepted or logged."
        )

    tab_predict, tab_global, tab_eval = st.tabs(
        [
            "Churn Prediction & Local SHAP",
            "Global Feature Importance (SHAP)",
            "Model Evaluation & Comparison",
        ]
    )

    with tab_predict:
        st.subheader("Customer Profile Input")
        with st.form("customer_churn_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Demographics & Tenure**")
                gender = st.selectbox("Gender", ALLOWED_VALUES["gender"], key="inp_gender")
                senior_label = st.selectbox(
                    "Senior Citizen",
                    options=[0, 1],
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    key="inp_SeniorCitizen",
                )
                partner = st.selectbox("Partner", ALLOWED_VALUES["Partner"], key="inp_Partner")
                dependents = st.selectbox("Dependents", ALLOWED_VALUES["Dependents"], key="inp_Dependents")
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, step=1, key="inp_tenure")

            with col2:
                st.markdown("**Subscribed Services**")
                phone_service = st.selectbox("Phone Service", ALLOWED_VALUES["PhoneService"], key="inp_PhoneService")
                multiple_lines = st.selectbox("Multiple Lines", ALLOWED_VALUES["MultipleLines"], key="inp_MultipleLines")
                internet_service = st.selectbox("Internet Service", ALLOWED_VALUES["InternetService"], key="inp_InternetService")
                online_security = st.selectbox("Online Security", ALLOWED_VALUES["OnlineSecurity"], key="inp_OnlineSecurity")
                online_backup = st.selectbox("Online Backup", ALLOWED_VALUES["OnlineBackup"], key="inp_OnlineBackup")
                device_protection = st.selectbox("Device Protection", ALLOWED_VALUES["DeviceProtection"], key="inp_DeviceProtection")

            with col3:
                st.markdown("**Support, Streaming & Billing**")
                tech_support = st.selectbox("Tech Support", ALLOWED_VALUES["TechSupport"], key="inp_TechSupport")
                streaming_tv = st.selectbox("Streaming TV", ALLOWED_VALUES["StreamingTV"], key="inp_StreamingTV")
                streaming_movies = st.selectbox("Streaming Movies", ALLOWED_VALUES["StreamingMovies"], key="inp_StreamingMovies")
                contract = st.selectbox("Contract Type", ALLOWED_VALUES["Contract"], key="inp_Contract")
                paperless_billing = st.selectbox("Paperless Billing", ALLOWED_VALUES["PaperlessBilling"], key="inp_PaperlessBilling")
                payment_method = st.selectbox("Payment Method", ALLOWED_VALUES["PaymentMethod"], key="inp_PaymentMethod")
                monthly_charges = st.number_input(
                    "Monthly Charges ($)",
                    min_value=0.01,
                    max_value=500.0,
                    step=1.0,
                    format="%.2f",
                    key="inp_MonthlyCharges",
                )
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=50000.0,
                    step=10.0,
                    format="%.2f",
                    key="inp_TotalCharges",
                )

            submitted = st.form_submit_button("Predict Churn & Explain with SHAP", type="primary", use_container_width=True)

        # Normalize dependent service fields safely if user selected "No" internet/phone
        normalized_multiple = "No phone service" if phone_service == "No" else multiple_lines
        if internet_service == "No":
            normalized_sec = "No internet service"
            normalized_bak = "No internet service"
            normalized_dev = "No internet service"
            normalized_tech = "No internet service"
            normalized_tv = "No internet service"
            normalized_mov = "No internet service"
        else:
            normalized_sec = online_security
            normalized_bak = online_backup
            normalized_dev = device_protection
            normalized_tech = tech_support
            normalized_tv = streaming_tv
            normalized_mov = streaming_movies

        if internet_service == "No" and any(
            v != "No internet service"
            for v in (online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies)
        ):
            st.info("Internet Service is 'No': internet-dependent add-ons were automatically normalized to 'No internet service' for consistent scoring.")

        if phone_service == "No" and multiple_lines != "No phone service":
            st.info("Phone Service is 'No': Multiple Lines was automatically normalized to 'No phone service'.")

        raw_payload = {
            "gender": gender,
            "SeniorCitizen": senior_label,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": normalized_multiple,
            "InternetService": internet_service,
            "OnlineSecurity": normalized_sec,
            "OnlineBackup": normalized_bak,
            "DeviceProtection": normalized_dev,
            "TechSupport": normalized_tech,
            "StreamingTV": normalized_tv,
            "StreamingMovies": normalized_mov,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        if submitted or "last_result" not in st.session_state or True:
            try:
                input_df = validate_customer_input(raw_payload, expected_cols)
                if tenure == 0 and total_charges > 0:
                    st.warning("Tenure is 0 months with non-zero Total Charges. Verify billing input if unexpected.")
                pred_res = predict_with_local_shap(pipeline, explainer, input_df)
                risk_label, risk_color, action_text = classify_risk_tier(pred_res["probability"])

                st.divider()
                st.subheader("Prediction Result")
                m1, m2, m3 = st.columns([1.2, 1.2, 1.6])
                m1.metric("Predicted Class", pred_res["predicted_label"])
                m2.metric("Churn Probability", f"{pred_res['probability']:.2%}")
                with m3:
                    st.markdown("**Risk Classification**")
                    st.markdown(
                        f'<span class="risk-badge" style="background-color:{risk_color};">{risk_label}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(action_text)

                gauge_fig = render_probability_gauge(pred_res["probability"], risk_label, risk_color)
                st.pyplot(gauge_fig, use_container_width=True)
                plt.close(gauge_fig)

                st.subheader("Individual SHAP Explanation & Reasoning")
                shap_col, text_col = st.columns([1.35, 1.0])
                with shap_col:
                    wf_fig = render_local_waterfall(pred_res)
                    st.pyplot(wf_fig, use_container_width=True)
                    plt.close(wf_fig)

                with text_col:
                    st.markdown("#### Why the Model Made This Prediction")
                    st.write(
                        f"Starting from the model's log-odds base value (`{pred_res['base_value']:+.3f}`), "
                        f"the customer's features combine to produce a churn probability of **{pred_res['probability']:.2%}** "
                        f"(**{risk_label}**)."
                    )
                    st.markdown("**Top Factors Increasing Churn Risk (+SHAP):**")
                    for _, row in pred_res["top_positive"].iterrows():
                        st.markdown(f"- `{row['feature']}`: **`+{row['shap_value']:.4f}`**")

                    st.markdown("**Top Factors Supporting Retention (-SHAP):**")
                    for _, row in pred_res["top_negative"].iterrows():
                        st.markdown(f"- `{row['feature']}`: **`{row['shap_value']:.4f}`**")

            except ValueError as val_err:
                st.error(f"Invalid input detected: {val_err}")
            except Exception as err:
                st.error(f"Prediction failed safely: {err}")

    with tab_global:
        st.subheader("Global Churn Drivers (SHAP TreeExplainer)")
        st.write(
            "Global SHAP importance aggregates individual feature attributions across 1,000 stratified training customers "
            "to show which signals drive predictions across the entire portfolio."
        )
        g_col1, g_col2 = st.columns([1.0, 1.2])
        with g_col1:
            if not top10_shap_df.empty:
                st.markdown("#### Top 10 Global Features (Mean |SHAP Value|)")
                st.dataframe(
                    top10_shap_df.rename(columns={"feature": "Feature", "mean_abs_shap": "Mean |SHAP|"}),
                    use_container_width=True,
                    hide_index=True,
                )
            top10_img = SHAP_FIGURES_DIR / "shap_top10_features.png"
            if top10_img.exists():
                st.image(str(top10_img), caption="Top 10 Churn-Driving Features", use_container_width=True)

        with g_col2:
            beeswarm_img = SHAP_FIGURES_DIR / "shap_summary_beeswarm.png"
            if beeswarm_img.exists():
                st.image(str(beeswarm_img), caption="Global SHAP Beeswarm Summary Plot", use_container_width=True)

    with tab_eval:
        st.subheader("Cross-Validation & Final Held-Out Test Metrics")
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Test ROC-AUC", f"{test_metrics.get('roc_auc', 0):.4f}")
        k2.metric("Test PR-AUC", f"{test_metrics.get('pr_auc', 0):.4f}")
        k3.metric("Test Recall", f"{test_metrics.get('recall', 0):.4f}")
        k4.metric("Test F1", f"{test_metrics.get('f1', 0):.4f}")
        k5.metric("Test Precision", f"{test_metrics.get('precision', 0):.4f}")
        k6.metric("Test Accuracy", f"{test_metrics.get('accuracy', 0):.4f}")

        if tuning_data:
            st.markdown("#### Tuned Model Best Hyperparameters (`GridSearchCV`, 5-Fold StratifiedKFold)")
            st.json({k: {"best_params": v.get("best_params"), "cv_roc_auc": v.get("best_roc_auc_cv")} for k, v in tuning_data.items()})

        e_col1, e_col2 = st.columns(2)
        cv_comp_img = FIGURES_DIR / "07_cv_model_comparison.png"
        test_eval_img = FIGURES_DIR / "10_final_test_evaluation.png"
        if cv_comp_img.exists():
            with e_col1:
                st.image(str(cv_comp_img), caption="5-Fold Stratified CV Comparison", use_container_width=True)
        if test_eval_img.exists():
            with e_col2:
                st.image(str(test_eval_img), caption="Held-Out Test Evaluation (n=1,409)", use_container_width=True)


if __name__ == "__main__":
    main()
