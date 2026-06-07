"""
train.py - Credit Card Fraud Detection Model Training
------------------------------------------------------
This script:
1. Loads the Kaggle creditcard.csv dataset
2. Preprocesses and splits the data
3. Handles class imbalance with SMOTE
4. Trains an XGBoost classifier
5. Evaluates with F1, Precision, Recall
6. Saves the trained model using pickle
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1.  Load Data
# ─────────────────────────────────────────────
def load_data(path: str = "creditcard.csv") -> pd.DataFrame:
    """Load the Kaggle creditcard.csv dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download it from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "Place creditcard.csv in the project root folder."
        )
    print(f"[INFO] Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Fraud cases : {df['Class'].sum()} "
          f"({df['Class'].mean() * 100:.2f}%)")
    return df


# ─────────────────────────────────────────────
# 2.  Preprocess
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Scale 'Amount' and 'Time', drop originals, separate features / labels.
    The PCA columns (V1–V28) are already scaled by Kaggle.
    """
    scaler = StandardScaler()

    df = df.copy()
    df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
    df["scaled_time"]   = scaler.fit_transform(df[["Time"]])
    df.drop(columns=["Amount", "Time"], inplace=True)

    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y, scaler


# ─────────────────────────────────────────────
# 3.  Train / Test Split  +  SMOTE
# ─────────────────────────────────────────────
def split_and_oversample(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split data then apply SMOTE only on the training set."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[INFO] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
    print(f"[INFO] Applying SMOTE to balance training set ...")

    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"[INFO] After SMOTE  →  "
          f"Legit: {(y_train_res == 0).sum()}  |  "
          f"Fraud: {(y_train_res == 1).sum()}")
    return X_train_res, X_test, y_train_res, y_test


# ─────────────────────────────────────────────
# 4.  Train XGBoost
# ─────────────────────────────────────────────
def train_model(X_train, y_train, random_state: int = 42) -> XGBClassifier:
    """Train an XGBoost classifier."""
    print("[INFO] Training XGBoost classifier ...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("[INFO] Training complete.")
    return model


# ─────────────────────────────────────────────
# 5.  Evaluate
# ─────────────────────────────────────────────
def evaluate(model: XGBClassifier, X_test, y_test) -> dict:
    """Print and return evaluation metrics."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1        = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    roc_auc   = roc_auc_score(y_test, y_proba)

    print("\n" + "=" * 50)
    print("         MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print("=" * 50)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "roc_auc": roc_auc,
    }


# ─────────────────────────────────────────────
# 6.  SHAP – Global Feature Importance Plot
# ─────────────────────────────────────────────
def save_shap_summary(model: XGBClassifier, X_test, output_path: str = "shap_summary.png"):
    """Generate and save a SHAP summary bar plot."""
    print("[INFO] Generating SHAP summary plot ...")
    explainer   = shap.TreeExplainer(model)
    # Use a sample of 500 rows to keep it fast
    sample      = X_test.sample(min(500, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[INFO] SHAP summary saved → {output_path}")


# ─────────────────────────────────────────────
# 7.  Save Model & Feature Names
# ─────────────────────────────────────────────
def save_model(model, feature_names, path: str = "model.pkl"):
    """Persist the model and feature names with pickle."""
    payload = {"model": model, "feature_names": list(feature_names)}
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"[INFO] Model saved → {path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Step 1 – Load
    df = load_data("creditcard.csv")

    # Step 2 – Preprocess
    X, y, _ = preprocess(df)

    # Step 3 – Split + SMOTE
    X_train, X_test, y_train, y_test = split_and_oversample(X, y)

    # Step 4 – Train
    model = train_model(X_train, y_train)

    # Step 5 – Evaluate
    metrics = evaluate(model, X_test, y_test)

    # Step 6 – SHAP summary
    save_shap_summary(model, X_test)

    # Step 7 – Save model
    save_model(model, X.columns)

    print("\n[DONE] All artifacts saved. Run `streamlit run app.py` to launch the UI.")
