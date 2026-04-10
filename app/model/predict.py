import logging
from pathlib import Path

import joblib
import numpy as np

from .preprocessing import preprocess_text

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"


class FakeNewsPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.model = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train it with: python app/model/train.py --data dataset.csv"
            )
        self.model = joblib.load(self.model_path)
        logger.info("Loaded fake news model from %s", self.model_path)

    def predict(self, text: str, language: str = "english", threshold: float = 0.5) -> dict:
        if self.model is None:
            self.load()

        uses_tfidf = hasattr(self.model, "named_steps") and "vectorizer" in self.model.named_steps
        model_input = [preprocess_text(text, language=language)] if uses_tfidf else [text]

        probabilities = self.model.predict_proba(model_input)[0]
        classes = list(self.model.classes_)
        best_index = int(probabilities.argmax())
        label = classes[best_index]
        confidence = float(probabilities[best_index])
        reasons = self._explain_tfidf(model_input[0], label) if uses_tfidf else self._embedding_reasons(label)

        prediction = label if confidence >= threshold else "UNCERTAIN"
        return {
            "prediction": prediction,
            "raw_prediction": label,
            "confidence": round(confidence, 4),
            "language": language,
            "threshold": threshold,
            "reasons": reasons,
        }

    def _explain_tfidf(self, processed_text: str, label: str) -> list[str]:
        try:
            vectorizer = self.model.named_steps["vectorizer"]
            classifier = self.model.named_steps["classifier"]
            matrix = vectorizer.transform([processed_text])
            feature_names = np.array(vectorizer.get_feature_names_out())

            if hasattr(classifier, "base_estimator"):
                classifier = classifier.base_estimator
            if hasattr(classifier, "estimator"):
                classifier = classifier.estimator

            if hasattr(classifier, "coef_"):
                coef = classifier.coef_[0]
                class_positive = list(self.model.classes_)[1]
                sign = 1 if label == class_positive else -1
                scores = matrix.toarray()[0] * coef * sign
            else:
                log_probs = classifier.feature_log_prob_
                class_index = list(classifier.classes_).index(label)
                other_index = 1 - class_index
                scores = matrix.toarray()[0] * (log_probs[class_index] - log_probs[other_index])

            top_indices = np.argsort(scores)[-5:][::-1]
            keywords = [feature_names[index] for index in top_indices if scores[index] > 0]
            if keywords:
                return [
                    f"Influential terms matched patterns the model learned for {label.lower()} news: {', '.join(keywords[:5])}.",
                    "The article was compared against TF-IDF phrase patterns from the training corpus.",
                    "The confidence score reflects the classifier probability after calibration.",
                ]
        except Exception:
            logger.exception("Could not generate TF-IDF explanation")

        return self._fallback_reasons(label)

    def _embedding_reasons(self, label: str) -> list[str]:
        return [
            f"The multilingual embedding model placed this text closer to {label.lower()} examples from training.",
            "Semantic similarity was evaluated across sentence-level meaning rather than only exact keywords.",
            "The confidence score reflects the calibrated classifier probability.",
        ]

    def _fallback_reasons(self, label: str) -> list[str]:
        return [
            f"The model found stronger evidence for {label.lower()} than the alternate class.",
            "The decision uses learned language patterns from the trained fake and real news corpus.",
            "Use the confidence threshold to flag low-certainty cases as uncertain.",
        ]


predictor = FakeNewsPredictor()
