import importlib
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_production_assets():
    """Load serialized assets, rebuilding in memory if pickle/sklearn versions mismatch."""
    try:
        model = joblib.load(BASE_DIR / "churn_model.pkl")
        scaler = joblib.load(BASE_DIR / "scaler.pkl")
        encoders = joblib.load(BASE_DIR / "encoders.pkl")
        feature_cols = joblib.load(BASE_DIR / "feature_columns.pkl")
        return model, scaler, encoders, feature_cols, None
    except Exception:
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        import train_model

        importlib.reload(train_model)
        return train_model.train_and_save_artifacts(
            base_dir=BASE_DIR, save_to_disk=False, verbose=False
        )


def load_model_metrics(fallback_summary=None):
    """Load saved evaluation metrics if available, or return the rebuilt summary."""
    if fallback_summary is not None:
        return fallback_summary
    metrics_path = BASE_DIR / "model_metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


model, scaler, encoders, feature_cols, rebuilt_summary = load_production_assets()
metrics_summary = load_model_metrics(rebuilt_summary)

st.title("📞 Telecom Customer Retention & Churn Risk Hub")
st.markdown("Adjust the real-time operational usage metrics below to predict customer cancellation risk profiles.")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📋 Account Profile")
    state = st.selectbox("Customer State", options=sorted(encoders["State"].classes_))
    account_length = st.number_input("Account Length (Weeks Active)", min_value=1, max_value=300, value=100)
    area_code = st.selectbox("Area Code", options=[408, 415, 510])
    intl_plan = st.radio("International Plan?", options=["No", "Yes"])
    vmail_plan = st.radio("Voice Mail Plan?", options=["No", "Yes"])
    vmail_msg = st.number_input("Number of Voicemail Messages", min_value=0, max_value=60, value=0)

with col2:
    st.subheader("☀️ Day & Evening Use")
    day_mins = st.number_input("Total Day Minutes", min_value=0.0, max_value=400.0, value=180.0)
    day_calls = st.number_input("Total Day Calls", min_value=0, max_value=200, value=100)
    day_charge = day_mins * 0.17004
    st.caption(f"Calculated Day Charge: ${day_charge:.2f}")

    eve_mins = st.number_input("Total Evening Minutes", min_value=0.0, max_value=400.0, value=200.0)
    eve_calls = st.number_input("Total Evening Calls", min_value=0, max_value=200, value=100)
    eve_charge = eve_mins * 0.08501
    st.caption(f"Calculated Evening Charge: ${eve_charge:.2f}")

with col3:
    st.subheader("🌙 Night & International")
    night_mins = st.number_input("Total Night Minutes", min_value=0.0, max_value=400.0, value=200.0)
    night_calls = st.number_input("Total Night Calls", min_value=0, max_value=200, value=100)
    night_charge = night_mins * 0.045
    st.caption(f"Calculated Night Charge: ${night_charge:.2f}")

    intl_mins = st.number_input("Total International Minutes", min_value=0.0, max_value=50.0, value=10.0)
    intl_calls = st.number_input("Total International Calls", min_value=0, max_value=30, value=3)
    intl_charge = intl_mins * 0.27
    st.caption(f"Calculated Intl Charge: ${intl_charge:.2f}")

    st.divider()
    cust_service_calls = st.slider("Customer Service Calls Made", min_value=0, max_value=10, value=1)

raw_input = {
    "State": encoders["State"].transform([state])[0],
    "Account length": account_length,
    "Area code": area_code,
    "International plan": encoders["International plan"].transform([intl_plan])[0],
    "Voice mail plan": encoders["Voice mail plan"].transform([vmail_plan])[0],
    "Number vmail messages": vmail_msg,
    "Total day minutes": day_mins,
    "Total day calls": day_calls,
    "Total day charge": day_charge,
    "Total eve minutes": eve_mins,
    "Total eve calls": eve_calls,
    "Total eve charge": eve_charge,
    "Total night minutes": night_mins,
    "Total night calls": night_calls,
    "Total night charge": night_charge,
    "Total intl minutes": intl_mins,
    "Total intl calls": intl_calls,
    "Total intl charge": intl_charge,
    "Customer service calls": cust_service_calls,
}

input_df = pd.DataFrame([raw_input])[feature_cols]

st.divider()

if st.button("Evaluate Churn Risk Profile", type="primary"):
    scaled_features = scaler.transform(input_df)
    prob = model.predict_proba(scaled_features)[0][1]
    risk_score = prob * 100

    st.header("🔍 Diagnostic Evaluation")

    if risk_score >= 70:
        st.error(f"🔴 CRITICAL RISK PROFILE: {risk_score:.1f}% Risk of Imminent Churn.")
        st.write("**Recommended Intervention:** Provide direct retention discounts. Flag account for account management outreach.")
    elif risk_score >= 35:
        st.warning(f"🟡 ELEVATED RISK PROFILE: {risk_score:.1f}% Risk of Churn.")
        st.write("**Recommended Intervention:** Trigger an automated engagement email or check-in questionnaire.")
    else:
        st.success(f"🟢 HEALTHY ACCOUNT PROFILE: {risk_score:.1f}% Churn Probability.")
        st.write("**Recommended Intervention:** Account remains stable. Excellent candidate for up-selling standard features.")

if metrics_summary:
    with st.expander("📊 Model Evaluation & Benchmark Comparison"):
        ds = metrics_summary["dataset"]
        st.caption(
            f"Dataset: {ds['total_rows']} rows "
            f"({ds['train_rows']} train / {ds['test_rows']} test) — "
            f"Churned: {ds['churn_count']} ({ds['churn_rate_pct']}%) | "
            f"Active Production Model: {metrics_summary['best_model']}"
        )
        comparison_df = pd.DataFrame(metrics_summary["models"]).rename(
            columns={
                "model": "Model",
                "train_accuracy": "Train Accuracy (%)",
                "test_accuracy": "Test Accuracy (%)",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score",
                "roc_auc": "ROC-AUC",
            }
        )
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
