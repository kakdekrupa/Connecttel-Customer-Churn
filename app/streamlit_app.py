"""
ConnectTel Customer Churn Predictor — Streamlit App
Dark corporate theme with an animated prediction pipeline, live risk gauge,
and per-customer SHAP factor breakdown.

Run from the project root:  streamlit run app/streamlit_app.py
"""

import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────
# PAGE CONFIG + THEME
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ConnectTel Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
:root { --panel:#121e33; --line:#263855; --text:#e8eef8; --muted:#96a6bf;
        --accent:#4cc3ff; --danger:#ff7a7a; --safe:#3ddc97; }
.stApp { background:#0c1524; color:var(--text); font-family:'IBM Plex Sans',sans-serif; }
#MainMenu, footer, header { visibility:hidden; }
.block-container { max-width:1120px; padding-top:2rem; }
.ct-header { border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:12px; }
.ct-title { font-size:30px; font-weight:700; margin:0; }
.ct-subtitle { color:var(--muted); margin:4px 0 0; }
.ct-heading { font-size:18px; font-weight:600; margin:0 0 4px; }
.ct-note { color:var(--muted); font-size:14px; margin:0 0 8px; }
.st-key-profile, .st-key-result, .st-key-factors {
    background:var(--panel); border-color:var(--line); border-radius:12px; padding:22px; }
.stButton button { background:var(--accent); color:#06121f; border:0;
    border-radius:8px; font-weight:600; min-height:46px; }
.stButton button:hover { background:#7ad3ff; color:#06121f; }
.stButton button:focus-visible { outline:3px solid #fff; outline-offset:2px; }
.pipeline { display:flex; margin:8px 0; }
.step { flex:1; text-align:center; font-size:12px; color:var(--muted);
    border-top:3px solid var(--line); padding-top:8px; }
.step-active { color:var(--accent); border-color:var(--accent); font-weight:600; }
.step-done { color:var(--safe); border-color:var(--safe); }
.verdict { font-size:22px; font-weight:700; margin:0; }
.factor { margin-top:14px; font-size:14px; }
.factor-head { display:flex; justify-content:space-between; gap:12px; margin-bottom:6px; }
.track { background:#0c1524; border-radius:4px; height:8px; overflow:hidden; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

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
    '<div class="ct-header"><p class="ct-title">📡 ConnectTel churn predictor</p>'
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
# PIPELINE RENDERER
# ─────────────────────────────────────────────────────────────────────────
STEPS = ["Input Received", "Preprocessing", "Model Scoring", "Result Ready"]


def render_pipeline(active_index, placeholder):
    """Steps before active_index are done, that one is active, the rest pending."""
    steps = ""
    for i, label in enumerate(STEPS):
        state = "step-done" if i < active_index else "step-active" if i == active_index else ""
        mark = "✓ " if i < active_index else ""
        steps += f'<div class="step {state}">{mark}{label}</div>'
    placeholder.markdown(f'<div class="pipeline">{steps}</div>', unsafe_allow_html=True)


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
        pipeline_slot = st.empty()

        # Step 0: Input received
        render_pipeline(0, pipeline_slot)
        time.sleep(0.35)

        # Step 1: Preprocessing — build the aligned feature row
        render_pipeline(1, pipeline_slot)
        input_dict = {
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                f"Contract_{contract}": 1,
                f"InternetService_{internet_service}": 1,
                "TechSupport_Yes": 1 if tech_support == "Yes" else 0,
            }
        input_df = pd.DataFrame([input_dict]).reindex(columns=model_columns, fill_value=0)
        time.sleep(0.45)

        # Step 2: Model scoring
        render_pipeline(2, pipeline_slot)
        proba = model.predict_proba(input_df)[0][1]
        shap_values = explainer.shap_values(input_df)
        row_shap = shap_values[0] if not isinstance(shap_values, list) else shap_values[1][0]
        time.sleep(0.5)

        # Step 3: Done — hold briefly so the user sees all checkmarks, then clear
        render_pipeline(4, pipeline_slot)  # 4 = all steps show as done
        time.sleep(0.5)
        pipeline_slot.empty()  # remove the pipeline entirely — result takes its place, no leftover gap

        is_high_risk = proba > 0.5
        color = "#ff7a7a" if is_high_risk else "#3ddc97"
        verdict = "High churn risk" if is_high_risk else "Low churn risk"

        with st.container(border=True, key="result"):
            st.markdown(f'<p class="verdict" style="color:{color}">{verdict}</p>'
                        '<p class="ct-note">Estimated chance of churn. The marker shows the 50% cut-off.</p>',
                        unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#96a6bf"},
                    "bar": {"color": color, "thickness": 0.35},
                    "bgcolor": "#1b2a45",
                    "borderwidth": 0,
                    "threshold": {"line": {"color": "#e8eef8", "width": 3}, "thickness": 0.8, "value": 50},
                },
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=240,
                              margin=dict(l=30, r=30, t=20, b=10), font={"color": "#e8eef8"})
            st.plotly_chart(fig, use_container_width=True)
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
            pct = round(row["abs_impact"] / max_abs * 100)
            bar = "#ff7a7a" if row["impact"] > 0 else "#4cc3ff"
            direction = "▲ Raises risk" if row["impact"] > 0 else "▼ Lowers risk"
            rows += (f'<div class="factor"><div class="factor-head">'
                     f'<span>{describe_feature(row["feature"], row["value"])}</span>'
                     f'<span style="color:{bar}">{direction}</span></div>'
                     f'<div class="track"><div style="width:{pct}%;height:100%;background:{bar}"></div></div></div>')

        with st.container(border=True, key="factors"):
            st.markdown('<p class="ct-heading">Why this score</p>'
                        '<p class="ct-note">The five strongest factors for this customer. Longer bars matter more.</p>'
                        + rows, unsafe_allow_html=True)

    else:
        with st.container(border=True, key="result"):
            st.markdown('<p class="ct-heading">No prediction yet</p>'
                        '<p class="ct-note">Fill in the customer profile and select Run prediction. '
                        'You will see the churn probability, a recommended action and the main factors.</p>',
                        unsafe_allow_html=True)
