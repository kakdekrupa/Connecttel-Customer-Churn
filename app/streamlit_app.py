"""
ConnectTel Customer Churn Predictor — Streamlit App
Plain light theme with a risk summary and per-customer SHAP factor table.

Run from the project root:  streamlit run app/streamlit_app.py
"""

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────
# PAGE CONFIG + THEME
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ConnectTel Churn Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
#MainMenu, footer, header { visibility:hidden; }
.block-container { max-width:1080px; padding-top:1.5rem; }
.ct-header { border-bottom:1px solid #d5d9de; padding-bottom:12px; margin-bottom:8px; }
.ct-title { font-size:22px; font-weight:600; margin:0; }
.ct-subtitle, .ct-note { color:#5b636e; font-size:14px; margin:2px 0 8px; }
.ct-heading { font-size:16px; font-weight:600; margin:0 0 4px; }
.ct-score { font-size:40px; font-weight:600; line-height:1.2; margin:0; font-variant-numeric:tabular-nums; }
.scale { position:relative; height:8px; background:#e5e7eb; margin:10px 0 4px; }
.scale-fill { height:100%; }
.scale-mark { position:absolute; left:50%; top:-4px; width:2px; height:16px; background:#1a1d21; }
.factors { width:100%; border-collapse:collapse; font-size:14px; }
.factors th, .factors td { border:0; border-bottom:1px solid #e5e7eb; padding:8px 4px; text-align:left; }
.factors .num { text-align:right; font-variant-numeric:tabular-nums; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────
# LOAD MODEL + EXPLAINER (cached so this only runs once per session)
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/churn_model.pkl")
    model_columns = joblib.load("models/model_columns.pkl")
    explainer = shap.TreeExplainer(model)
    return model, model_columns, explainer


model, model_columns, explainer = load_artifacts()

# ─────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="ct-header"><p class="ct-title">ConnectTel churn predictor</p>'
    '<p class="ct-subtitle">Check how likely a customer is to leave, and see what drives the score.</p></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([5, 7], gap="large")

# ─────────────────────────────────────────────────────────────────────────
# INPUT CARD
# ─────────────────────────────────────────────────────────────────────────
with left, st.container(border=True, key="profile"):
    st.markdown('<p class="ct-heading">Customer profile</p>', unsafe_allow_html=True)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    col1, col2 = st.columns(2)
    with col1:
        monthly_charges = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=1.0)
    with col2:
        total_charges = st.number_input("Total charges ($)", 0.0, 10000.0, 840.0, step=10.0)
    contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    tech_support = st.radio("Tech support", ["Yes", "No"], horizontal=True)
    predict_clicked = st.button("Run prediction", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────
# FEATURE LABELS
# ─────────────────────────────────────────────────────────────────────────
FEATURE_NAMES = {
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "TechSupport_Yes": "Has tech support",
}


def describe_feature(column, value):
    """Readable label for a model column, including this customer's value."""
    if column == "tenure":
        return f"Tenure: {value:.0f} months"
    if column in ("MonthlyCharges", "TotalCharges"):
        return f"{FEATURE_NAMES[column]}: &#36;{value:,.0f}"
    name = FEATURE_NAMES.get(column, column.replace("InternetService", "Internet service").replace("_", ": "))
    return f"{name}: {'yes' if value else 'no'}"


# ─────────────────────────────────────────────────────────────────────────
# PREDICTION FLOW
# ─────────────────────────────────────────────────────────────────────────
with right:
    if predict_clicked:
        input_dict = {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                f"Contract_{contract}": 1,
                f"InternetService_{internet_service}": 1,
                "TechSupport_Yes": 1 if tech_support == "Yes" else 0,
            }
        input_df = pd.DataFrame([input_dict]).reindex(columns=model_columns, fill_value=0)

        proba = model.predict_proba(input_df)[0][1]
        shap_values = explainer.shap_values(input_df)
        row_shap = shap_values[0] if not isinstance(shap_values, list) else shap_values[1][0]


        is_high_risk = proba > 0.5
        color = "#b42318" if is_high_risk else "#1e7a46"
        verdict = "High churn risk" if is_high_risk else "Low churn risk"

        with st.container(border=True, key="result"):
            st.markdown(
                f'<p class="ct-heading">Churn probability</p>'
                f'<p class="ct-score">{proba * 100:.1f}%</p>'
                f'<p style="color:{color};font-weight:600;margin:0">{verdict}</p>'
                f'<div class="scale"><div class="scale-fill" style="width:{proba * 100:.1f}%;background:{color}"></div>'
                '<div class="scale-mark"></div></div>'
                '<p class="ct-note">Model estimate. The mark shows the 50% high-risk cut-off.</p>',
                unsafe_allow_html=True)
            if is_high_risk:
                st.warning("Recommend routing this customer to the retention team.")
            else:
                st.success("Customer appears stable. No action needed.")

        factor_df = (
            pd.DataFrame({"feature": model_columns, "impact": row_shap, "value": input_df.iloc[0].values})
            .assign(abs_impact=lambda d: d["impact"].abs())
            .sort_values("abs_impact", ascending=False)
            .head(5)
        )
        max_abs = factor_df["abs_impact"].max() or 1

        rows = ""
        for _, row in factor_df.iterrows():
            tint = "#b42318" if row["impact"] > 0 else "#1e7a46"
            direction = "Raises risk" if row["impact"] > 0 else "Lowers risk"
            rows += (f'<tr><td>{describe_feature(row["feature"], row["value"])}</td>'
                     f'<td style="color:{tint}">{direction}</td>'
                     f'<td class="num">{row["impact"]:+.3f}</td></tr>')

        with st.container(border=True, key="factors"):
            st.markdown('<p class="ct-heading">Main factors</p>'
                        '<p class="ct-note">Top five SHAP values for this customer. '
                        'They are model units, not percentage points.</p>'
                        '<table class="factors"><tr><th>Factor</th><th>Effect</th><th class="num">SHAP</th></tr>'
                        + rows + '</table>', unsafe_allow_html=True)

    else:
        with st.container(border=True, key="result"):
            st.markdown('<p class="ct-heading">No prediction yet</p>'
                        '<p class="ct-note">Fill in the customer profile and select Run prediction. '
                        'You will see the churn probability, a recommended action and the main factors.</p>',
                        unsafe_allow_html=True)
