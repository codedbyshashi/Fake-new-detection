import argparse
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from .preprocessing import combine_title_text, normalize_label, preprocess_batch
except ImportError:
    from preprocessing import combine_title_text, normalize_label, preprocess_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "metrics.csv"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"


class SentenceTransformerVectorizer:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts, y=None):
        return self

    def transform(self, texts):
        return self.model.encode(list(texts), show_progress_bar=False, normalize_embeddings=True)


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"title", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["label"])
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["content"] = df.apply(lambda row: combine_title_text(row["title"], row["text"]), axis=1)
    df = df[df["content"].str.strip().astype(bool)].copy()
    df["label"] = df["label"].apply(normalize_label)
    return df


def build_models(feature_mode: str):
    if feature_mode == "embeddings":
        return {
            "Logistic Regression": Pipeline([
                ("encoder", SentenceTransformerVectorizer()),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]),
            "SVM": Pipeline([
                ("encoder", SentenceTransformerVectorizer()),
                ("classifier", CalibratedClassifierCV(LinearSVC(class_weight="balanced"))),
            ]),
        }

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    return {
        "Logistic Regression": Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Naive Bayes": Pipeline([
            ("vectorizer", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("classifier", MultinomialNB()),
        ]),
        "SVM": Pipeline([
            ("vectorizer", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("classifier", CalibratedClassifierCV(LinearSVC(class_weight="balanced"))),
        ]),
    }


def evaluate(name: str, model, x_test, y_test) -> dict:
    predictions = model.predict(x_test)
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, pos_label="FAKE"),
        "recall": recall_score(y_test, predictions, pos_label="FAKE"),
        "f1": f1_score(y_test, predictions, pos_label="FAKE"),
    }
    logger.info("\n%s\n%s", name, classification_report(y_test, predictions))
    return metrics


def save_confusion_matrix(model, x_test, y_test) -> None:
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=["FAKE", "REAL"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["FAKE", "REAL"], yticklabels=["FAKE", "REAL"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Best Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()


def train(dataset_path: str, language: str, feature_mode: str, oversample: bool) -> None:
    df = load_dataset(dataset_path)
    logger.info("Loaded %s records", len(df))
    x = preprocess_batch(df["content"].tolist(), language=language) if feature_mode == "tfidf" else df["content"].tolist()
    y = df["label"].tolist()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    if oversample:
        sampler = RandomOverSampler(random_state=42)
        x_train_frame, y_train = sampler.fit_resample(pd.DataFrame({"text": x_train}), y_train)
        x_train = x_train_frame["text"].tolist()

    results = []
    best_model = None
    best_score = -1.0
    best_name = ""
    for name, model in build_models(feature_mode).items():
        logger.info("Training %s", name)
        model.fit(x_train, y_train)
        metrics = evaluate(name, model, x_test, y_test)
        results.append(metrics)
        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_model = model
            best_name = name

    pd.DataFrame(results).sort_values("f1", ascending=False).to_csv(METRICS_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    if feature_mode == "tfidf" and hasattr(best_model, "named_steps"):
        joblib.dump(best_model.named_steps["vectorizer"], VECTORIZER_PATH)
    else:
        VECTORIZER_PATH.write_text("Embeddings mode stores encoder inside model.pkl\n", encoding="utf-8")

    save_confusion_matrix(best_model, x_test, y_test)
    logger.info("Best model: %s with F1 %.4f", best_name, best_score)
    logger.info("Saved model to %s", MODEL_PATH)
    logger.info("Saved metrics to %s", METRICS_PATH)
    logger.info("Saved confusion matrix to %s", CONFUSION_MATRIX_PATH)


def parse_args():
    parser = argparse.ArgumentParser(description="Train fake news detection models.")
    parser.add_argument("--data", required=True, help="Path to CSV with title,text,label columns.")
    parser.add_argument("--language", default="english", help="NLTK stopword language for TF-IDF preprocessing.")
    parser.add_argument("--features", choices=["tfidf", "embeddings"], default="tfidf")
    parser.add_argument("--oversample", action="store_true", help="Use random oversampling on the training split.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data, args.language, args.features, args.oversample)
