import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.database import save_feedback, save_prediction
from app.model.predict import predictor
from app.services.article_extractor import extract_article_text

logger = logging.getLogger(__name__)
router = APIRouter()

FEEDBACK_PATH = Path(__file__).resolve().parents[1] / "feedback.csv"


class PredictRequest(BaseModel):
    text: str = ""
    source_url: Optional[str] = Field(default=None, max_length=2048)
    language: str = Field(default="english")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    prediction: Literal["FAKE", "REAL", "UNCERTAIN"]
    confidence: float
    language: str
    threshold: float
    reasons: list[str]
    source_url: Optional[str] = None
    analyzed_text_preview: str


class FeedbackRequest(BaseModel):
    text: str = ""
    source_url: Optional[str] = Field(default=None, max_length=2048)
    user_label: Literal["FAKE", "REAL"]
    prediction: Optional[Literal["FAKE", "REAL", "UNCERTAIN"]] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    language: str = "english"


@router.post("/predict", response_model=PredictResponse)
def predict_news(payload: PredictRequest):
    text = payload.text.strip()
    source_url = str(payload.source_url).strip() if payload.source_url else None
    if not text and source_url:
        text = extract_article_text(source_url)
    if not text:
        raise HTTPException(status_code=400, detail="Paste article text or provide a Source URL.")

    try:
        result = predictor.predict(text=text, language=payload.language, threshold=payload.threshold)
        result["source_url"] = source_url
        result["analyzed_text_preview"] = text[:240]
        save_prediction(
            {
                "text": text,
                "source_url": source_url,
                "prediction": result["prediction"],
                "raw_prediction": result["raw_prediction"],
                "confidence": result["confidence"],
                "language": payload.language,
                "threshold": payload.threshold,
            }
        )
        logger.info(
            "Prediction=%s raw=%s confidence=%.4f language=%s",
            result["prediction"],
            result["raw_prediction"],
            result["confidence"],
            payload.language,
        )
        return result
    except FileNotFoundError as exc:
        logger.exception("Model file missing")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@router.post("/feedback")
def submit_feedback(payload: FeedbackRequest):
    text = payload.text.strip()
    source_url = str(payload.source_url).strip() if payload.source_url else None
    if not text and source_url:
        text = extract_article_text(source_url)
    if not text:
        raise HTTPException(status_code=400, detail="Paste article text or provide a Source URL.")

    saved_to_mysql = save_feedback(
        {
            "text": text,
            "source_url": source_url,
            "user_label": payload.user_label,
            "prediction": payload.prediction,
            "confidence": payload.confidence,
            "language": payload.language,
        }
    )

    is_new = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["created_at", "text", "source_url", "user_label", "prediction", "confidence", "language"],
        )
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "text": text,
                "source_url": source_url or "",
                "user_label": payload.user_label,
                "prediction": payload.prediction or "",
                "confidence": "" if payload.confidence is None else payload.confidence,
                "language": payload.language,
            }
        )

    logger.info("Stored feedback user_label=%s prediction=%s", payload.user_label, payload.prediction)
    return {
        "message": "Feedback stored successfully.",
        "stored_in_mysql": saved_to_mysql,
        "stored_in_csv": True,
    }
