import logging
import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    text: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    prediction: Mapped[str] = mapped_column(String(20))
    raw_prediction: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float] = mapped_column(Float)
    language: Mapped[str] = mapped_column(String(50))
    threshold: Mapped[float] = mapped_column(Float)


class FeedbackRecord(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    text: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    user_label: Mapped[str] = mapped_column(String(20))
    prediction: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str] = mapped_column(String(50))


def _database_url() -> str:
    explicit_url = os.getenv("DATABASE_URL")
    if explicit_url:
        return explicit_url

    user = os.getenv("MYSQL_USER", "root")
    password = quote_plus(os.getenv("MYSQL_PASSWORD", "Shashi@8195"))
    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "3306")
    database = os.getenv("MYSQL_DATABASE", "fake_news_detection")
    return f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4"


engine = create_engine(_database_url(), pool_pre_ping=True, pool_recycle=3600)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db() -> None:
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("MySQL tables are ready")
    except SQLAlchemyError:
        logger.exception("Could not initialize MySQL. CSV fallback will still work for feedback.")


def save_prediction(payload: dict[str, Any]) -> None:
    try:
        with SessionLocal() as session:
            session.add(PredictionRecord(**payload))
            session.commit()
    except SQLAlchemyError:
        logger.exception("Could not save prediction to MySQL")


def save_feedback(payload: dict[str, Any]) -> bool:
    try:
        with SessionLocal() as session:
            session.add(FeedbackRecord(**payload))
            session.commit()
        return True
    except SQLAlchemyError:
        logger.exception("Could not save feedback to MySQL")
        return False
