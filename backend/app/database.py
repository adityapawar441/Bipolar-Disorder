"""Database setup. An explicit database URL always selects exactly that database."""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from .config import settings

Base = declarative_base()
engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, connect_args=(
    {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    with SessionLocal() as db:
        yield db


def init_db():
    from .models import schema  # Register tables before creating them.
    Base.metadata.create_all(bind=engine)
