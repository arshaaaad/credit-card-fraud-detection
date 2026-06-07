"""
utils.py - Shared Utility Functions
-------------------------------------
Helper functions used by both train.py and app.py:
  - load_model()       : Load pickled model + feature names
  - predict_fraud()    : Run inference on a single transaction
  - get_shap_values()  : Compute per-sample SHAP values
  - make_waterfall()   : Build a SHAP waterfall chart (Plotly)
  - feature_info()     : Return human-readable feature descriptions
"""

import pickle
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
from typing import Tuple, Dict, List


# ─────────────────────────────────────────────
# 1.  Load Model
# ─────────────────────────────────────────────
def load_model(path: str = "model.pkl") -> Tuple:
    """
    Load the saved model and feature names from a pickle file.

    Returns
    -------
    model        : Trained XGBClassifier
    feature_names: List[str]
    """
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload["model"], payload["feature_names"]


# ─────────────────────────────────────────────
# 2.  Predict
# ─────────────────────────────────────────────
def predict_fraud(model, feature_names: List[str], input_values: Dict) -> Tuple[int, float]:
    """
    Run inference on a single transaction.

    Parameters
    ----------
    model         : Trained XGBClassifier
    feature_names : List of feature column names the model expects
    input_values  : Dict mapping feature name → value

    Returns
    -------
    prediction    : 0 (Legit) or 1 (Fraud)
    probability   : Fraud probability (0.0 – 1.0)
    """
    row = pd.DataFrame([input_values], columns=feature_names)
    prediction  = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    return prediction, probability


# ─────────────────────────────────────────────
# 3.  SHAP Values
# ─────────────────────────────────────────────
def get_shap_values(model, feature_names: List[str], input_values: Dict):
    """
    Compute SHAP values for a single input row.

    Returns
    -------
    explainer    : shap.TreeExplainer
    shap_values  : np.ndarray of shape (1, n_features)
    row          : pd.DataFrame (the input row)
    """
    row       = pd.DataFrame([input_values], columns=feature_names)
    explainer = shap.TreeExplainer(model)
    sv        = explainer.shap_values(row)      # shape: (1, n_features)
    return explainer, sv, row


# ─────────────────────────────────────────────
# 4.  Waterfall Chart (Plotly)
# ─────────────────────────────────────────────
def make_waterfall_chart(
    model,
    feature_names: List[str],
    input_values: Dict,
    top_n: int = 15,
) -> go.Figure:
    """
    Build an interactive Plotly waterfall chart showing the top-N SHAP
    contributions for a single prediction.

    Parameters
    ----------
    model         : Trained XGBClassifier
    feature_names : Feature column names
    input_values  : Dict of feature name → value
    top_n         : How many top features to display

    Returns
    -------
    fig : plotly.graph_objects.Figure
    """
    explainer, sv, row = get_shap_values(model, feature_names, input_values)

    shap_vals   = sv[0]                         # 1-D array
    base_value  = float(explainer.expected_value)

    # Sort by absolute importance
    indices     = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_shap     = [shap_vals[i]     for i in indices]
    top_values   = [row.iloc[0, i]   for i in indices]

    # Reverse so highest bar is at the top
    top_features = top_features[::-1]
    top_shap     = top_shap[::-1]
    top_values   = top_values[::-1]

    colors = ["#EF4444" if v > 0 else "#22C55E" for v in top_shap]

    labels = [
        f"{feat}  (val={val:.3f})"
        for feat, val in zip(top_features, top_values)
    ]

    fig = go.Figure(go.Bar(
        x=top_shap,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in top_shap],
        textposition="outside",
    ))

    fig.update_layout(
        title=dict(
            text=f"SHAP Waterfall — Top {top_n} Feature Contributions<br>"
                 f"<sub>Base value: {base_value:.4f} | "
                 f"Red = pushes toward Fraud | Green = pushes toward Legit</sub>",
            font=dict(size=15),
        ),
        xaxis_title="SHAP Value (impact on model output)",
        yaxis_title="Feature",
        height=max(400, top_n * 36),
        margin=dict(l=20, r=80, t=80, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        xaxis=dict(zeroline=True, zerolinecolor="#888", zerolinewidth=1.5),
    )
    return fig


# ─────────────────────────────────────────────
# 5.  Feature Descriptions (for UI tooltips)
# ─────────────────────────────────────────────
def feature_info() -> Dict[str, str]:
    """
    Human-readable description for each feature.
    V1–V28 are PCA-transformed; Amount/Time are original.
    """
    info = {f"V{i}": f"PCA Component {i} (anonymised)" for i in range(1, 29)}
    info["scaled_amount"] = "Standardised transaction amount"
    info["scaled_time"]   = "Standardised seconds elapsed since first transaction"
    return info
