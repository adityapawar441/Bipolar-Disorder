"""
routers/assessment.py
CRUD and longitudinal history tracking endpoints for MDQ screening assessments.
"""

from datetime import timezone
import json
from jose import JWTError, jwt
from sqlalchemy.exc import IntegrityError
from ..config import settings
from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.schema import User, Assessment, AssessmentReceipt
from ..schemas.assessment import (
    AssessmentSaveRequest,
    AssessmentResponse, AssessmentSummary,
    HistoryTrendPoint
)
from ..auth import get_current_user

router = APIRouter(prefix="/assessments", tags=["Assessments"])

@router.post("/", response_model=AssessmentResponse, status_code=status.HTTP_201_CREATED)
def save_assessment(
    payload: AssessmentSaveRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        verified = jwt.decode(payload.save_token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM],
                              audience="assessment-save", options={"require_aud": True, "require_exp": True, "require_jti": True})
        record = verified["record"]
    except (JWTError, KeyError, ValueError):
        raise HTTPException(422, "This saved result is invalid or expired. Complete a new assessment.")
    receipt_key = (current_user.id, verified["jti"])
    existing = db.get(AssessmentReceipt, receipt_key)
    if existing:
        return format_assessment(db.get(Assessment, existing.assessment_id))
    answers = record["responses"]
    assessment = Assessment(
        user_id=current_user.id, model_used=record["model_used"], prediction_label=record["prediction_label"],
        risk_score=record["risk_score"], risk_indicator=record["risk_indicator"], symptom_count=record["symptom_count"],
        co_occurrence=bool(answers["co_occurrence"]), impairment_level=answers["impairment_level"],
        family_history=bool(answers["family_history"]), responses_json=json.dumps(answers),
        shap_summary_json=json.dumps(record["shap_summary"]), lime_summary_json=json.dumps(record["lime_summary"]),
        journal_text=record["journal_text"], journal_sentiment=json.dumps(record["journal_sentiment"])
    )
    db.add(assessment)
    db.flush()
    db.add(AssessmentReceipt(user_id=receipt_key[0], receipt_id=receipt_key[1], assessment_id=assessment.id))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.get(AssessmentReceipt, receipt_key)
        if existing is None:
            raise
        assessment = db.get(Assessment, existing.assessment_id)

    return format_assessment(assessment)

@router.get("/", response_model=List[AssessmentSummary])
def get_user_assessments(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db),
    offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100),
):
    fields = (Assessment.id, Assessment.model_used, Assessment.prediction_label, Assessment.risk_score,
              Assessment.risk_indicator, Assessment.symptom_count, Assessment.created_at)
    rows = db.query(*fields).filter(Assessment.user_id == current_user.id).order_by(
        Assessment.created_at.desc(), Assessment.id.desc()).offset(offset).limit(limit)
    return [{**row._mapping, "created_at": row.created_at.replace(tzinfo=timezone.utc)} for row in rows]


@router.get("/history/trend", response_model=List[HistoryTrendPoint])
def get_history_trend(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db),
    offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100),
):
    recent = get_user_assessments(current_user, db, offset, limit)
    return [{
        **a, "date": a["created_at"].date().isoformat(), "timestamp": a["created_at"].isoformat(),
        "risk_percentage": round(a["risk_score"] * 100, 1),
    } for a in reversed(recent)]


@router.get("/{assessment_id}", response_model=AssessmentResponse)
def get_assessment_by_id(
    assessment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    assessment = db.query(Assessment).filter(
        Assessment.id == assessment_id,
        Assessment.user_id == current_user.id
    ).first()
    if not assessment:
        raise HTTPException(status_code=404, detail="Assessment record not found.")

    return format_assessment(assessment)

def format_assessment(a: Assessment) -> Dict[str, Any]:
    return {
        "id": a.id,
        "model_used": a.model_used,
        "prediction_label": a.prediction_label,
        "risk_score": a.risk_score,
        "risk_indicator": a.risk_indicator,
        "symptom_count": a.symptom_count,
        "co_occurrence": bool(a.co_occurrence),
        "impairment_level": a.impairment_level,
        "family_history": bool(a.family_history),
        "journal_text": a.journal_text,
        "journal_sentiment": json.loads(a.journal_sentiment) if a.journal_sentiment else None,
        "responses": json.loads(a.responses_json) if a.responses_json else {},
        "shap_summary": json.loads(a.shap_summary_json) if a.shap_summary_json else None,
        "lime_summary": json.loads(a.lime_summary_json) if a.lime_summary_json else None,
        "created_at": a.created_at.replace(tzinfo=timezone.utc)
    }
