"""Automated tests for the Streamlit application, input validation, SHAP, and AppTest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import (
    METADATA_PATH,
    PRESETS,
    classify_risk_tier,
    load_model_and_explainer,
    predict_with_local_shap,
    render_local_waterfall,
    render_probability_gauge,
    validate_customer_input,
)


def _expected_columns() -> list[str]:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return list(metadata["raw_input_columns"])


def test_presets_predictions_risk_tiers_and_shap() -> None:
    """Verify predictions, risk tiers, gauge, and local SHAP across preset profiles."""
    pipeline, explainer = load_model_and_explainer()
    expected_cols = _expected_columns()

    high_df = validate_customer_input(PRESETS["High-Risk Customer (Month-to-Month Fiber)"], expected_cols)
    low_df = validate_customer_input(PRESETS["Low-Risk Customer (2-Year AutoPay)"], expected_cols)

    high_res = predict_with_local_shap(pipeline, explainer, high_df)
    low_res = predict_with_local_shap(pipeline, explainer, low_df)

    high_tier, high_color, _ = classify_risk_tier(high_res["probability"])
    low_tier, low_color, _ = classify_risk_tier(low_res["probability"])

    assert high_tier == "HIGH RISK"
    assert low_tier == "LOW RISK"
    assert high_res["probability"] > low_res["probability"]
    assert not high_res["top_positive"].empty
    assert not low_res["top_negative"].empty

    fig_gauge = render_probability_gauge(high_res["probability"], high_tier, high_color)
    fig_wf = render_local_waterfall(high_res)
    plt.close(fig_gauge)
    plt.close(fig_wf)


def test_invalid_inputs_handled_safely() -> None:
    """Verify validation rejects out-of-range, invalid category, and missing inputs."""
    expected_cols = _expected_columns()
    base = dict(PRESETS["Low-Risk Customer (2-Year AutoPay)"])

    bad_tenure = dict(base, tenure=-5)
    with pytest.raises(ValueError):
        validate_customer_input(bad_tenure, expected_cols)

    bad_monthly = dict(base, MonthlyCharges=-10.0)
    with pytest.raises(ValueError):
        validate_customer_input(bad_monthly, expected_cols)

    bad_total = dict(base, TotalCharges=-1.0)
    with pytest.raises(ValueError):
        validate_customer_input(bad_total, expected_cols)

    bad_contract = dict(base, Contract="Weekly")
    with pytest.raises(ValueError):
        validate_customer_input(bad_contract, expected_cols)

    missing_field = dict(base)
    missing_field.pop("Contract")
    with pytest.raises(ValueError):
        validate_customer_input(missing_field, expected_cols)

    # Zero-tenure customer with blank TotalCharges must be handled safely
    zero_tenure = dict(base, tenure=0, TotalCharges=" ")
    df_zero = validate_customer_input(zero_tenure, expected_cols)
    assert float(df_zero.loc[0, "TotalCharges"]) == 0.0


def test_streamlit_app_renders_and_switches_presets() -> None:
    """Run Streamlit AppTest smoke test across High-Risk, Medium-Risk, and Low-Risk presets."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    # Default preset is High-Risk
    assert any(m.label == "Predicted Class" and m.value == "Churn" for m in at.metric)

    # Switch to Low-Risk preset via sidebar selectbox + Load Preset button
    at.sidebar.selectbox[0].set_value("Low-Risk Customer (2-Year AutoPay)").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Predicted Class" and m.value == "No Churn" for m in at.metric)

    # Switch to Medium-Risk preset
    at.sidebar.selectbox[0].set_value("Medium-Risk Customer (1-Year DSL)").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Churn Probability" for m in at.metric)
