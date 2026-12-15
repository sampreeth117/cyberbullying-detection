"""Inference and word-level contribution helpers for cyberbullying detection."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np

from src.config import CATEGORY_DISPLAY_NAMES, SVC_MODEL_PATH, VECTORIZER_PATH
from src.preprocessing import clean_text


@dataclass
class PredictionResult:
    """Structured prediction output for a single text input."""

    raw_text: str
    cleaned_text: str
    label: str
    display_label: str
    is_cyberbullying: bool
    confidence: float
    probabilities: Dict[str, float]
    top_words: List[Tuple[str, float]]


class CyberbullyingPredictor:
    """Loads persisted TF-IDF vectorizer and SVC model for inference."""

    def __init__(self, model=None, vectorizer=None) -> None:
        if model is None or vectorizer is None:
            if not SVC_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
                raise FileNotFoundError(
                    "Trained model artifacts not found. Run `python -m src.train` first."
                )
            self.model = joblib.load(SVC_MODEL_PATH)
            self.vectorizer = joblib.load(VECTORIZER_PATH)
        else:
            self.model = model
            self.vectorizer = vectorizer

        self.feature_names = self.vectorizer.get_feature_names_out()

    def _extract_top_words(self, tfidf_vec, top_k: int = 8) -> List[Tuple[str, float]]:
        """Return the highest-weighted TF-IDF terms present in the input text."""
        nonzero_indices = tfidf_vec.nonzero()[1]
        if len(nonzero_indices) == 0:
            return []

        scores = tfidf_vec.toarray()[0]
        ranked = sorted(
            ((self.feature_names[idx], float(scores[idx])) for idx in nonzero_indices),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(word, round(score, 4)) for word, score in ranked[:top_k]]

    def predict(self, text: str) -> PredictionResult:
        """Classify a single text string into one of the 6 cyberbullying categories."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        cleaned = clean_text(text)
        if not cleaned:
            return PredictionResult(
                raw_text=text,
                cleaned_text="",
                label="not_cyberbullying",
                display_label=CATEGORY_DISPLAY_NAMES["not_cyberbullying"],
                is_cyberbullying=False,
                confidence=1.0,
                probabilities={c: (1.0 if c == "not_cyberbullying" else 0.0) for c in self.model.classes_},
                top_words=[],
            )

        vec = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(vec)[0]
        classes = list(self.model.classes_)
        best_idx = int(np.argmax(probs))
        label = str(classes[best_idx])

        prob_map = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probs)}
        return PredictionResult(
            raw_text=text,
            cleaned_text=cleaned,
            label=label,
            display_label=CATEGORY_DISPLAY_NAMES.get(label, label),
            is_cyberbullying=(label != "not_cyberbullying"),
            confidence=round(float(probs[best_idx]), 4),
            probabilities=prob_map,
            top_words=self._extract_top_words(vec),
        )

    def predict_batch(self, texts: List[str]) -> List[PredictionResult]:
        """Classify a list of text strings."""
        results = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                results.append(
                    PredictionResult(
                        raw_text=str(text),
                        cleaned_text="",
                        label="not_cyberbullying",
                        display_label=CATEGORY_DISPLAY_NAMES["not_cyberbullying"],
                        is_cyberbullying=False,
                        confidence=1.0,
                        probabilities={c: (1.0 if c == "not_cyberbullying" else 0.0) for c in self.model.classes_},
                        top_words=[],
                    )
                )
            else:
                results.append(self.predict(text))
        return results
