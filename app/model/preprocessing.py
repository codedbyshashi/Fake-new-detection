import logging
import re
import string
from functools import lru_cache
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

SUPPORTED_STOPWORD_LANGUAGES = {
    "arabic",
    "azerbaijani",
    "basque",
    "bengali",
    "catalan",
    "chinese",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "greek",
    "hebrew",
    "hinglish",
    "hungarian",
    "indonesian",
    "italian",
    "kazakh",
    "nepali",
    "norwegian",
    "portuguese",
    "romanian",
    "russian",
    "slovene",
    "spanish",
    "swedish",
    "tajik",
    "turkish",
}


def ensure_nltk_resources() -> None:
    resources = {
        "punkt": ("tokenizers/punkt",),
        "punkt_tab": ("tokenizers/punkt_tab",),
        "stopwords": ("corpora/stopwords",),
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    }
    for package, paths in resources.items():
        if not any(_resource_exists(path) for path in paths):
            logger.info("Downloading NLTK resource: %s", package)
            nltk.download(package, quiet=True)


def _resource_exists(path: str) -> bool:
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False


@lru_cache(maxsize=64)
def _stop_words(language: str) -> set[str]:
    normalized = (language or "english").lower()
    if normalized not in SUPPORTED_STOPWORD_LANGUAGES:
        normalized = "english"
    try:
        return set(stopwords.words(normalized))
    except LookupError:
        ensure_nltk_resources()
        return set(stopwords.words(normalized))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def combine_title_text(title: str | None, text: str | None) -> str:
    return f"{title or ''} {text or ''}".strip()


def normalize_label(label: object) -> str:
    value = str(label).strip().upper()
    fake_values = {"0", "FAKE", "FALSE", "MISINFORMATION"}
    real_values = {"1", "REAL", "TRUE", "LEGIT"}
    if value in fake_values:
        return "FAKE"
    if value in real_values:
        return "REAL"
    raise ValueError(f"Unsupported label value: {label}")


def preprocess_text(text: str, language: str = "english") -> str:
    ensure_nltk_resources()
    value = (text or "").lower()
    value = re.sub(r"http\S+|www\.\S+", " ", value)
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\d+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    try:
        tokens = word_tokenize(value)
    except LookupError:
        ensure_nltk_resources()
        tokens = word_tokenize(value)

    stops = _stop_words(language)
    cleaned: List[str] = []
    for token in tokens:
        if token in stops or len(token) <= 1:
            continue
        if language.lower() == "english":
            token = _lemmatizer().lemmatize(token)
        cleaned.append(token)
    return " ".join(cleaned)


def preprocess_batch(texts: Iterable[str], language: str = "english") -> list[str]:
    return [preprocess_text(text, language=language) for text in texts]
