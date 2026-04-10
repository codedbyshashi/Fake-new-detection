import logging

import trafilatura
from fastapi import HTTPException

logger = logging.getLogger(__name__)


def extract_article_text(source_url: str) -> str:
    downloaded = trafilatura.fetch_url(source_url)
    if not downloaded:
        raise HTTPException(status_code=400, detail="Could not fetch article from Source URL.")

    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract readable article text from Source URL.")

    logger.info("Extracted %s characters from %s", len(text), source_url)
    return text.strip()
