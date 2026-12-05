"""
assessment.py
Pydantic schemas for MDQ assessment submissions, predictions, explanations, and historical records.
"""

from typing import Optional, Dict, Any, List, Literal
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

ModelKey = Literal["decision_tree", "random_forest", "svm", "logistic_regression", "xgboost"]


class MDQResponses(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q1_hyper: int = Field(strict=True, ge=0, le=1)
    q2_irritable: int = Field(strict=True, ge=0, le=1)
    q3_self_confident: int = Field(strict=True, ge=0, le=1)
    q4_less_sleep: int = Field(strict=True, ge=0, le=1)
    q5_talkative: int = Field(strict=True, ge=0, le=1)
    q6_racing_thoughts: int = Field(strict=True, ge=0, le=1)
    q7_distracted: int = Field(strict=True, ge=0, le=1)
    q8_more_energy: int = Field(strict=True, ge=0, le=1)
    q9_more_active: int = Field(strict=True, ge=0, le=1)
    q10_more_social: int = Field(strict=True, ge=0, le=1)
    q11_hypersexual: int = Field(strict=True, ge=0, le=1)
    q12_reckless: int = Field(strict=True, ge=0, le=1)
    q13_spending: int = Field(strict=True, ge=0, le=1)
    co_occurrence: int = Field(strict=True, ge=0, le=1)
    impairment_level: int = Field(strict=True, ge=0, le=3)
    family_history: int = Field(strict=True, ge=0, le=1)

class AssessmentPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    responses: MDQResponses
    model_key: ModelKey = "xgboost"
    journal_text: Optional[str] = Field(default=None, max_length=10000)

class ShapItem(BaseModel):
    feature: str
    display_name: str
    user_value: float
    shap_value: float
    abs_impact: float
    direction: str
    interpretation: str

class LimeItem(BaseModel):
    rule: str
    feature: str
    display_name: str
    weight: float
    abs_weight: float
    direction: str
    interpretation: str

class ExplanationPayload(BaseModel):
    shap_available: bool
    lime_available: bool
    shap_unit: Literal["probability", "log_odds"]
    model_used: str
    probability_positive: float
    top_risk_drivers: List[str]
    protective_factors: List[str]
    shap_explanations: List[ShapItem]
    lime_explanations: List[LimeItem]

class AssessmentPredictResponse(BaseModel):
    disclaimer: str
    save_token: str
    model_used: str
    model_name: str
    prediction_label: int
    risk_score: float
    risk_indicator: str
    indicator_reasons: List[str]
    symptom_count: int
    clinical_mdq_status: Dict[str, Any]
    sentiment_analysis: Optional[Dict[str, Any]] = None
    explanation: Optional[ExplanationPayload] = None

class AssessmentSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    save_token: str = Field(min_length=1, max_length=200000)


class AssessmentSummary(BaseModel):
    id: int
    model_used: str
    prediction_label: int
    risk_score: float
    risk_indicator: str
    symptom_count: int
    created_at: datetime


class AssessmentResponse(AssessmentSummary):
    co_occurrence: bool
    impairment_level: int
    family_history: bool
    journal_text: Optional[str] = None
    journal_sentiment: Optional[Dict[str, Any]] = None
    responses: Optional[Dict[str, Any]] = None
    shap_summary: Optional[Dict[str, Any]] = None
    lime_summary: Optional[Dict[str, Any]] = None


class HistoryTrendPoint(BaseModel):
    id: int
    date: str
    timestamp: str
    risk_score: float
    risk_percentage: float
    risk_indicator: str
    symptom_count: int
    model_used: str
