"""
train_pipeline.py
Trains and evaluates 5 machine learning models on the MDQ dataset:
1. Decision Tree (matching the 2019 baseline paper)
2. Random Forest
3. Support Vector Machine (SVM)
4. Logistic Regression
5. XGBoost

Calculates authentic metrics (Accuracy, Precision, Recall, F1, ROC-AUC) on an 80/20 stratified test split.
Saves model artifacts and evaluation metrics to disk for real-time inference and explanation.
"""

import os
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .mdq_data import MDQ_FEATURE_KEYS

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARTIFACTS_DIR = os.environ.get("MINDSCREEN_ARTIFACTS_DIR") or os.path.join(BASE_DIR, "artifacts")
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
LIBRARY_VERSIONS = {package: version(package) for package in ("scikit-learn", "xgboost", "numpy", "joblib", "shap", "lime")}


def load_or_create_dataset() -> pd.DataFrame:
    """Loads custom dataset if available, otherwise benchmark dataset, or generates on the fly."""
    custom_path = os.path.join(DATA_DIR, "mdq_dataset.csv")
    benchmark_path = os.path.join(DATA_DIR, "mdq_benchmark_dataset.csv")

    if os.path.exists(custom_path):
        print(f"[ML Pipeline] Loading custom dataset from {custom_path}")
        return pd.read_csv(custom_path)
    elif os.path.exists(benchmark_path):
        print(f"[ML Pipeline] Loading benchmark dataset from {benchmark_path}")
        return pd.read_csv(benchmark_path)
    else:
        print("[ML Pipeline] Dataset not found. Generating reproducible clinical benchmark...")
        from data.generate_mdq_benchmark import generate_benchmark_data
        df = generate_benchmark_data(n_samples=1500, random_state=42)
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(benchmark_path, index=False)
        return df

def train_and_evaluate_all() -> Dict[str, Any]:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".training-", dir=ARTIFACTS_DIR) as temporary:
        return _train_bundle(Path(temporary))


def _train_bundle(temporary: Path):
    output = temporary / "models"
    output.mkdir()
    df = load_or_create_dataset()

    # Ensure required feature columns exist
    missing_cols = [c for c in MDQ_FEATURE_KEYS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required feature columns: {missing_cols}")
    if "target" not in df.columns:
        raise ValueError("Dataset must contain a binary 'target' column for classification.")

    X = df[MDQ_FEATURE_KEYS].values
    if not df["target"].isin([0, 1]).all() or df["target"].nunique() != 2:
        raise ValueError("Training targets must contain both binary classes 0 and 1.")
    if not all(df[key].isin(range(4) if key == "impairment_level" else [0, 1]).all() for key in MDQ_FEATURE_KEYS):
        raise ValueError("Training answers must match the questionnaire response ranges.")
    y = df["target"].values.astype(int)

    # 80/20 Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fit Scaler (used for distance/linear models: SVM & Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, output / "scaler.joblib")

    # Save representative background sample for SHAP Kernel/Tree explainers
    background_sample = X_train[:100]
    joblib.dump(background_sample, output / "background_sample.joblib")

    # Models definition
    models = {
        "decision_tree": {
            "name": "Decision Tree",
            "paper_role": "Rule-Based Tree Baseline",
            "model": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42),
            "use_scaled": False
        },
        "random_forest": {
            "name": "Random Forest",
            "paper_role": "Extension Ensemble",
            "model": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
            "use_scaled": False
        },
        "svm": {
            "name": "Support Vector Machine (SVM)",
            "paper_role": "Kernel Boundary Classifier",
            "model": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
            "use_scaled": True
        },
        "logistic_regression": {
            "name": "Logistic Regression",
            "paper_role": "Linear Odds Baseline",
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "use_scaled": True
        },
        "xgboost": {
            "name": "XGBoost",
            "paper_role": "Gradient Boosting",
            "model": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42),
            "use_scaled": False
        }
    }

    metrics_results = {}

    print("\n--- Training and Evaluating 5 Classifiers ---")
    for key, info in models.items():
        model = info["model"]
        is_scaled = info["use_scaled"]
        
        train_x = X_train_scaled if is_scaled else X_train
        test_x = X_test_scaled if is_scaled else X_test

        # Fit model
        model.fit(train_x, y_train)

        # Predictions
        y_pred = model.predict(test_x)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(test_x)[:, 1]
        else:
            y_prob = y_pred

        # Compute authentic metrics
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))

        # Save model weights
        model_path = output / f"model_{key}.joblib"
        joblib.dump(model, model_path)

        metrics_results[key] = {
            "id": key,
            "name": info["name"],
            "role": info["paper_role"],
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "use_scaled": is_scaled
        }

        print(f"[{info['name']}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    # Identify best performing model by ROC-AUC & F1
    best_model_key = max(metrics_results.keys(), key=lambda k: (metrics_results[k]["roc_auc"], metrics_results[k]["f1"]))
    
    generation = "models-" + uuid4().hex
    benchmark_payload = {
        "artifact_generation": generation,
        "python_version": platform.python_version(),
        "library_versions": LIBRARY_VERSIONS,
        "dataset_source": "custom" if os.path.isfile(os.path.join(DATA_DIR, "mdq_dataset.csv")) else "synthetic",
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "positive_rate": round(float(y.mean()), 4),
        "features": MDQ_FEATURE_KEYS,
        "best_model": best_model_key,
        "models": metrics_results
    }

    # Publish the manifest last so every reader uses one complete generation.
    manifest = temporary / "benchmark_metrics.json"
    manifest.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
    output.rename(Path(ARTIFACTS_DIR) / generation)
    manifest.replace(Path(ARTIFACTS_DIR) / manifest.name)

    print(f"\nSaved benchmark metrics and model artifacts to {ARTIFACTS_DIR}")
    print(f"Best overall model: {metrics_results[best_model_key]['name']}")
    return benchmark_payload

if __name__ == "__main__":
    train_and_evaluate_all()
