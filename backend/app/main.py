"""
main.py
MindScreen AI FastAPI application entry point.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import init_db
from .routers import auth, ml, assessment, imaging
from .routers.ml import DISCLAIMER

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Questionnaire screening and experimental research imaging.",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Routers
app.include_router(auth.router, prefix=settings.API_V1_STR)
app.include_router(ml.router, prefix=settings.API_V1_STR)
app.include_router(assessment.router, prefix=settings.API_V1_STR)
app.include_router(imaging.router, prefix=settings.API_V1_STR)

@app.get("/")
def read_root():
    return {
        "project": "MindScreen AI",
        "description": "Bipolar Disorder Screening & Explainable AI Platform",
        "version": settings.VERSION,
        "docs_url": "/docs",
        "disclaimer": DISCLAIMER
    }

@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "MindScreen AI Backend"}
