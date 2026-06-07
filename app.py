

import os
import numpy as np
import streamlit as st
from utils import load_model, predict_fraud, make_waterfall_chart, feature_info

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

─
st.markdown("""
<style>
    /* ---- fonts & base ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ---- header ---- */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f2744 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        border: 1px solid #334155;
    }
    .hero h1 { color: #f8fafc; font-size: 2rem; margin: 0 0 .4rem; }
    .hero p  { color: #94a3b8; margin: 0; font-size: 1rem; }

    /* ---- verdict boxes ---- */
    .verdict-fraud {
        background: #450a0a; border: 2px solid #dc2626;
        border-radius: 12px; padding: 1.2rem 1.5rem; color: #fca5a5;
    }
    .verdict-legit {
        background: #052e16; border: 2px solid #16a34a;
        border-radius: 12px; padding: 1.2rem 1.5rem; color: #86efac;
    }
    .verdict-fraud h2, .verdict-legit h2 { margin: 0 0 .3rem; font-size: 1.6rem; }
    .verdict-fraud p,  .verdict-legit p  { margin: 0; font-size: .95rem; }

    /* ---- metric cards ---- */
    .metric-card {
        background: #1e293b; border: 1px solid #334155;
        border-radius: 10px; padding: 1rem 1.2rem; text-align: center;
    }
    .metric-card .label { color: #94a3b8; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }
    .metric-card .value { color: #f8fafc; font-size: 1.7rem; font-weight: 700; margin-top: .2rem; }

    /* ---- section header ---- */
    .section-header { color: #cbd5e1; font-size: 1.05rem; font-weight: 600;
                      border-left: 3px solid #3b82f6; padding-left: .6rem; margin: 1.5rem 0 .8rem; }

    /* ---- sidebar ---- */
    [data-testid="stSidebar"] { background: #0f172a; }
    [data-testid="stSidebar"] label { color: #94a3b8 !important; font-size: .82rem !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model …")
def get_model():
    if not os.path.exists("model.pkl"):
        return None, None
    return load_model("model.pkl")

model, feature_names = get_model()
─
st.markdown("""
<div class="hero">
  <h1>🛡️ Credit Card Fraud Detector</h1>
  <p>Enter transaction features below. The XGBoost model will predict whether
     the transaction is <strong>fraudulent</strong> or <strong>legitimate</strong>,
     and explain its decision with SHAP values.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error(
        "**model.pkl not found.**\n\n"
        "Please train the model first:\n"
        "```\npython train.py\n```\n"
        "Make sure `creditcard.csv` is in the same folder."
    )
    st.stop()


fi   = feature_info()
vmin, vmax = -5.0, 5.0     # typical PCA range

st.sidebar.markdown("## ⚙️ Transaction Features")
st.sidebar.caption(
    "Use the sliders to set each feature value. "
    "V1–V28 are PCA-anonymised; the last two are scaled Amount & Time."
)

# Quick-fill buttons
col_a, col_b = st.sidebar.columns(2)
fill_fraud = col_a.button("🔴 Load Fraud Sample",  use_container_width=True)
fill_legit = col_b.button("🟢 Load Legit Sample",  use_container_width=True)


FRAUD_SEED = {
    "V1": -3.0, "V2": 3.5, "V3": -4.0, "V4": 4.2, "V5": -2.8,
    "V6": -1.8, "V7": -4.5, "V8": 1.0, "V9": -2.5, "V10": -5.0,
    "V11": 2.5, "V12": -4.0, "V13": 0.3, "V14": -5.0, "V15": 0.5,
    "V16": -2.2, "V17": -5.0, "V18": -1.5, "V19": 0.3, "V20": 0.5,
    "V21": 0.8, "V22": -0.2, "V23": -0.1, "V24": 0.0, "V25": 0.1,
    "V26": -0.1, "V27": 0.5, "V28": 0.3,
    "scaled_amount": 2.5, "scaled_time": -0.5,
}
LEGIT_SEED = {k: 0.0 for k in FRAUD_SEED}
LEGIT_SEED.update({"scaled_amount": -0.3, "scaled_time": 0.2})

# Session state defaults
if "seed" not in st.session_state:
    st.session_state["seed"] = {k: 0.0 for k in (feature_names or FRAUD_SEED)}

if fill_fraud:
    st.session_state["seed"] = FRAUD_SEED.copy()
if fill_legit:
    st.session_state["seed"] = LEGIT_SEED.copy()

input_values = {}
for feat in feature_names:
    default = float(st.session_state["seed"].get(feat, 0.0))
    if feat.startswith("V"):
        val = st.sidebar.slider(
            label=f"{feat}",
            min_value=vmin, max_value=vmax,
            value=np.clip(default, vmin, vmax),
            step=0.01,
            help=fi.get(feat, feat),
        )
    else:
        val = st.sidebar.slider(
            label=feat,
            min_value=-5.0, max_value=5.0,
            value=np.clip(default, -5.0, 5.0),
            step=0.01,
            help=fi.get(feat, feat),
        )
    input_values[feat] = val


st.sidebar.markdown("---")
run_button = st.sidebar.button("🔍 Analyse Transaction", use_container_width=True, type="primary")


if run_button:
    with st.spinner("Running inference …"):
        prediction, probability = predict_fraud(model, feature_names, input_values)

 
    col1, col2 = st.columns([1, 2])

    with col1:
        if prediction == 1:
            st.markdown(f"""
            <div class="verdict-fraud">
              <h2>⚠️ FRAUD DETECTED</h2>
              <p>This transaction has been flagged as <strong>fraudulent</strong>.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="verdict-legit">
              <h2>✅ LEGITIMATE</h2>
              <p>This transaction appears <strong>legitimate</strong>.</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        
        c1, c2 = st.columns(2)
        c1.markdown(f"""
        <div class="metric-card">
          <div class="label">Fraud Probability</div>
          <div class="value" style="color:{'#ef4444' if probability > 0.5 else '#22c55e'}">
            {probability:.1%}
          </div>
        </div>""", unsafe_allow_html=True)

        c2.markdown(f"""
        <div class="metric-card">
          <div class="label">Prediction</div>
          <div class="value">{'🔴 Fraud' if prediction == 1 else '🟢 Legit'}</div>
        </div>""", unsafe_allow_html=True)

        # Probability bar
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Risk Gauge</div>', unsafe_allow_html=True)
        st.progress(probability)
        st.caption(f"Fraud probability: **{probability:.4f}**")

    
    with col2:
        st.markdown('<div class="section-header">🔍 SHAP Explanation — Why this prediction?</div>',
                    unsafe_allow_html=True)
        with st.spinner("Computing SHAP values …"):
            fig = make_waterfall_chart(model, feature_names, input_values, top_n=15)
        st.plotly_chart(fig, use_container_width=True)

    
    st.markdown('<div class="section-header">📋 Input Feature Values</div>', unsafe_allow_html=True)
    df_display = (
        {"Feature": k, "Value": f"{v:.4f}", "Description": fi.get(k, "—")}
        for k, v in input_values.items()
    )
    st.dataframe(list(df_display), use_container_width=True, height=250)

else:
    
    st.info(
        "👈  **Adjust the feature sliders** in the sidebar, then click "
        "**Analyse Transaction** to see the fraud prediction and SHAP explanation.",
        icon="ℹ️",
    )

    st.markdown('<div class="section-header">How it works</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    col1.markdown("""
    **1 · Dataset**
    The model was trained on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
    (284,807 transactions, 0.17% fraud).
    """)
    col2.markdown("""
    **2 · Model**
    An **XGBoost** classifier trained after applying **SMOTE** to balance the
    severely imbalanced classes.
    """)
    col3.markdown("""
    **3 · Explainability**
    **SHAP** (SHapley Additive exPlanations) shows exactly which features
    pushed the model toward fraud or legitimate.
    """)
