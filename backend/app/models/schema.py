"""
schema.py
SQLAlchemy ORM models for Users, MDQ Assessments, and Model Benchmark metrics.
"""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from ..database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    assessments = relationship("Assessment", back_populates="user", cascade="all, delete-orphan")


class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    
    # ML Prediction outputs
    model_used = Column(String(50), default="xgboost")
    prediction_label = Column(Integer, nullable=False) # 0: Negative, 1: Positive
    risk_score = Column(Float, nullable=False)         # 0.0 to 1.0 probability
    risk_indicator = Column(String(50), nullable=False)# "Low Risk", "Moderate Risk", "Elevated Risk"
    
    # Clinical MDQ metrics
    symptom_count = Column(Integer, nullable=False)
    co_occurrence = Column(Boolean, default=False)
    impairment_level = Column(Integer, default=0)
    family_history = Column(Boolean, default=False)
    
    # Serialized detailed answers & XAI summaries
    responses_json = Column(Text, nullable=False)     # Full JSON of answers
    shap_summary_json = Column(Text, nullable=True)   # Top SHAP attributions
    lime_summary_json = Column(Text, nullable=True)   # Top LIME rules
    
    # Optional journal & sentiment
    journal_text = Column(Text, nullable=True)
    journal_sentiment = Column(Text, nullable=True)   # JSON analysis output

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    user = relationship("User", back_populates="assessments")


class AssessmentReceipt(Base):
    """Additive table: prior assessments stay readable without a receipt."""
    __tablename__ = "assessment_receipts"

    user_id = Column(Integer, ForeignKey("users.id"), primary_key=True)
    receipt_id = Column(String(36), primary_key=True)
    assessment_id = Column(Integer, ForeignKey("assessments.id"), nullable=False, unique=True)
