"""
explainers.py
Explainable AI (XAI) engine generating SHAP and LIME feature attributions for MDQ predictions.
Estimates how questionnaire responses contribute to the selected model output.
"""

from functools import lru_cache
from pathlib import Path
import json
import re
import warnings
from sklearn.exceptions import InconsistentVersionWarning
import joblib
import numpy as np
from typing import Dict, Any
import shap
from lime.lime_tabular import LimeTabularExplainer

from .mdq_data import MDQ_FEATURE_KEYS, FEATURE_DISPLAY_NAMES

from .train_pipeline import ARTIFACTS_DIR, LIBRARY_VERSIONS


@lru_cache(maxsize=12)
def load_artifact(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return joblib.load(path)


def get_artifacts(model_key: str = "xgboost"):
    root = Path(ARTIFACTS_DIR)
    manifest = json.loads((root / "benchmark_metrics.json").read_text(encoding="utf-8"))
    generation = manifest.get("artifact_generation")
    if generation is not None:
        if not re.fullmatch(r"models-[a-f0-9]{32}", generation):
            raise ValueError("Invalid artifact generation.")
        versions = manifest["library_versions"]
        if any(versions.get(k) != LIBRARY_VERSIONS[k] for k in ("scikit-learn", "xgboost", "numpy", "joblib")):
            raise ValueError("Installed libraries differ from the training bundle.")
        root = root / generation
    model = load_artifact(root / f"model_{model_key}.joblib")
    scaler = load_artifact(root / "scaler.joblib") if model_key in ("svm", "logistic_regression") else None
    bg_path = root / "background_sample.joblib"
    background = load_artifact(bg_path) if bg_path.is_file() else None
    return model, scaler, background


def explain_prediction(features_dict: Dict[str, Any], model_key: str = "xgboost") -> Dict[str, Any]:
    """
    Computes both SHAP and LIME explanations for an individual assessment.
    Returns structured JSON with values, directions, and human-readable clinical interpretations.
    """
    model, scaler, background = get_artifacts(model_key)

    # Prepare 1D feature vector
    raw_vector = np.array([float(features_dict[k]) for k in MDQ_FEATURE_KEYS])
    sample_2d = raw_vector.reshape(1, -1)

    # Use scaled vector if SVM or Logistic Regression
    is_scaled = model_key in ["svm", "logistic_regression"]
    inference_vector = scaler.transform(sample_2d) if is_scaled else sample_2d

    # 1. Base prediction and probability
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(inference_vector)[0]
        prob_pos = float(probs[1])
    else:
        pred = model.predict(inference_vector)[0]
        prob_pos = 1.0 if pred == 1 else 0.0

    # 2. SHAP Explanation
    shap_items = []
    try:
        if model_key in ["xgboost", "random_forest", "decision_tree"]:
            tree_explainer = shap.TreeExplainer(model)
            shap_raw = tree_explainer.shap_values(inference_vector)

            # Handle binary classification shapes
            if isinstance(shap_raw, list):
                # Class 1 (positive screening)
                vals = shap_raw[1][0] if len(shap_raw) > 1 else shap_raw[0][0]
            elif hasattr(shap_raw, "values"):
                vals = shap_raw.values[0]
            elif isinstance(shap_raw, np.ndarray):
                if shap_raw.ndim == 3:
                    vals = shap_raw[0, :, 1]
                elif shap_raw.ndim == 2:
                    vals = shap_raw[0]
                else:
                    vals = shap_raw
            else:
                vals = np.array(shap_raw)
        else:
            # Kernel Explainer for SVM / Logistic Regression
            if background is None:
                raise ValueError("The explanation background sample is missing.")
            predict_fn = lambda x: model.predict_proba(scaler.transform(x) if is_scaled else x)[:, 1]
            k_explainer = shap.KernelExplainer(predict_fn, background[:30])
            vals = k_explainer.shap_values(sample_2d, nsamples=40)[0]

        vals = np.asarray(vals, dtype=float)
        if vals.shape != (len(MDQ_FEATURE_KEYS),) or not np.isfinite(vals).all():
            raise ValueError("Invalid SHAP output.")
        for i, key in enumerate(MDQ_FEATURE_KEYS):
            val = float(vals[i])
            user_val = raw_vector[i]
            display_name = FEATURE_DISPLAY_NAMES.get(key, key)
            
            # Clinical interpretation text
            if val > 0.01:
                direction = "increases_risk"
                interp = f"Response '{user_val}' on {display_name} increased the model output."
            elif val < -0.01:
                direction = "decreases_risk"
                interp = f"Response '{user_val}' on {display_name} decreased the model output."
            else:
                direction = "neutral"
                interp = f"{display_name} had minimal impact on this prediction."

            shap_items.append({
                "feature": key,
                "display_name": display_name,
                "user_value": user_val,
                "shap_value": round(val, 4),
                "abs_impact": round(abs(val), 4),
                "direction": direction,
                "interpretation": interp
            })

        # Sort by absolute impact descending
        shap_items = sorted(shap_items, key=lambda x: x["abs_impact"], reverse=True)
    except Exception as e:
        print(f"[SHAP Explainer Warning] {e}")
        shap_items = []

    # 3. LIME Explanation
    lime_items = []
    try:
        def lime_predict_proba(arr):
            transformed = scaler.transform(arr) if is_scaled else arr
            return model.predict_proba(transformed)

        if background is None:
            raise ValueError("The explanation background sample is missing.")
        lime_explainer = LimeTabularExplainer(
            training_data=background, feature_names=MDQ_FEATURE_KEYS,
            class_names=["Negative model class", "Positive model class"], mode="classification", random_state=42,
        )
        exp = lime_explainer.explain_instance(
            data_row=raw_vector,
            predict_fn=lime_predict_proba,
            num_features=8,
            labels=(1,)
        )
        lime_list = exp.as_list(label=1)
        for rule, weight in lime_list:
            if not np.isfinite(weight):
                raise ValueError("Invalid LIME weight.")
            matched_key = None
            for k in MDQ_FEATURE_KEYS:
                if k in rule:
                    matched_key = k
                    break
            display_name = FEATURE_DISPLAY_NAMES.get(matched_key, rule) if matched_key else rule

            if weight > 0:
                direction = "increases_risk"
                interp = f"Condition '{rule}' increased the surrogate model output."
            else:
                direction = "decreases_risk"
                interp = f"Condition '{rule}' decreased the surrogate model output."

            lime_items.append({
                "rule": rule,
                "feature": matched_key or rule,
                "display_name": display_name,
                "weight": round(float(weight), 4),
                "abs_weight": round(abs(float(weight)), 4),
                "direction": direction,
                "interpretation": interp
            })
    except Exception as e:
        print(f"[LIME Explainer Warning] {e}")
        lime_items = []

    # Top drivers summaries
    top_risk_drivers = [item["display_name"] for item in shap_items if item["direction"] == "increases_risk"][:4]
    protective_factors = [item["display_name"] for item in shap_items if item["direction"] == "decreases_risk"][:3]

    return {
        "model_used": model_key,
        "probability_positive": prob_pos,
        "shap_available": bool(shap_items),
        "lime_available": bool(lime_items),
        "shap_unit": "log_odds" if model_key == "xgboost" else "probability",
        "top_risk_drivers": top_risk_drivers,
        "protective_factors": protective_factors,
        "shap_explanations": shap_items,
        "lime_explanations": lime_items
    }
