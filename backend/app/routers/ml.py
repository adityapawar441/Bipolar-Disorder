"""Questionnaire, benchmark and inference endpoints."""
import json
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException
from jose import jwt
from sklearn.exceptions import InconsistentVersionWarning

from ..config import settings
from ..ml.mdq_data import MDQ_QUESTIONS, MDQ_FEATURE_KEYS, evaluate_clinical_mdq
from ..ml.explainers import explain_prediction
from ..ml.sentiment import analyze_journal_sentiment
from ..ml.train_pipeline import ARTIFACTS_DIR
from ..schemas.assessment import AssessmentPredictRequest, AssessmentPredictResponse, ExplanationPayload

router = APIRouter(prefix="/ml", tags=["Machine Learning"])
DISCLAIMER = ("This is a screening/research tool. The MDQ result is a screening flag. "
              "Model scores are experimental and do not give a diagnosis or a person's probability of bipolar disorder.")


@router.get("/questions")
def get_questions():
    return {
        "questions": MDQ_QUESTIONS, "feature_keys": MDQ_FEATURE_KEYS,
        "instructions": "Think about periods at any time in your life when you felt or acted differently from your usual self. "
                        "Answer each question about those periods. Family history is a separate background question."
    }


@router.get("/models")
def get_model_benchmarks():
    try:
        with (Path(ARTIFACTS_DIR) / "benchmark_metrics.json").open() as source:
            metrics = json.load(source)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Benchmark artifacts are unavailable. Train the models and restart.") from exc
    metrics.setdefault("dataset_source", "unknown")
    return metrics


def compute_explanation(payload):
    try:
        return explain_prediction(payload.responses.model_dump(), model_key=payload.model_key)
    except (OSError, EOFError, ValueError, KeyError, AttributeError, ImportError, InconsistentVersionWarning) as exc:
        raise HTTPException(503, "Model artifacts are unavailable or incompatible. Train the models and restart.") from exc


@router.post("/predict", response_model=AssessmentPredictResponse)
def predict_assessment(payload: AssessmentPredictRequest):
    answers = payload.responses.model_dump()
    clinical = evaluate_clinical_mdq(answers)
    explanation = compute_explanation(payload)
    score = explanation["probability_positive"]
    # These three bands are app heuristics. The MDQ rule itself produces a binary flag.
    moderate_symptoms = clinical["symptom_count"] >= (5 if clinical["co_occurrence"] else 7)
    reasons = []
    if score >= 0.65 or clinical["is_positive_screen"]:
        indicator = "Elevated Risk"
        if clinical["is_positive_screen"]:
            reasons.append("Your answers met all three MDQ screening criteria.")
        if score >= 0.65:
            reasons.append("The selected model scored these answers in the elevated band.")
    elif score >= 0.35 or moderate_symptoms:
        indicator = "Moderate Risk"
        if moderate_symptoms:
            reasons.append("Your symptom count and timing met the app’s moderate screening threshold.")
        if score >= 0.35:
            reasons.append("The selected model scored these answers in the moderate band.")
    else:
        indicator = "Low Risk"
        reasons.append("The questionnaire pattern and model score both fell below the higher screening bands.")

    sentiment = analyze_journal_sentiment(payload.journal_text) if (payload.journal_text or "").strip() else None
    result = {
        "model_used": payload.model_key,
        "prediction_label": int(score >= 0.5), "risk_score": round(score, 4),
        "risk_indicator": indicator, "symptom_count": clinical["symptom_count"]
    }
    record = {
        **result, "responses": answers, "journal_text": payload.journal_text, "journal_sentiment": sentiment,
        "shap_summary": {"top_drivers": explanation["top_risk_drivers"], "protective": explanation["protective_factors"]}
                        if explanation["shap_available"] else None,
        "lime_summary": {"rules": explanation["lime_explanations"][:5]} if explanation["lime_available"] else None
    }
    # Guests retain their signed result until they explicitly choose to save it.
    save_token = jwt.encode({
        "aud": "assessment-save", "jti": str(uuid4()), "record": record,
        "exp": datetime.now(timezone.utc) + timedelta(days=7)
    }, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    model_names = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
                   "svm": "Support Vector Machine", "logistic_regression": "Logistic Regression", "xgboost": "XGBoost"}
    return {
        **result, "model_name": model_names[payload.model_key], "clinical_mdq_status": clinical,
        "sentiment_analysis": sentiment, "explanation": explanation, "save_token": save_token,
        "disclaimer": DISCLAIMER, "indicator_reasons": reasons
    }


@router.post("/explain", response_model=ExplanationPayload)
def explain_custom(payload: AssessmentPredictRequest):
    return compute_explanation(payload)
