"""Multi-model training, benchmarking, and artifact persistence."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BENCHMARK_METRICS_PATH,
    CATEGORIES,
    MODELS_DIR,
    RANDOM_STATE,
    SVC_MODEL_PATH,
    TEST_SIZE,
    TFIDF_PARAMS,
    VECTORIZER_PATH,
)
from src.dataset import load_dataset
from src.preprocessing import clean_corpus


def _compute_cyberbullying_fpr(
    y_true: np.ndarray, y_pred: np.ndarray, negative_label: str = "not_cyberbullying"
) -> float:
    """Compute False Positive Rate for flagging safe text as cyberbullying."""
    neg_mask = y_true == negative_label
    if not np.any(neg_mask):
        return 0.0
    false_positives = np.sum(y_pred[neg_mask] != negative_label)
    return float(false_positives / np.sum(neg_mask))


def _build_models() -> Dict[str, Any]:
    """Instantiate supervised classifiers for benchmarking."""
    return {
        "SVC (Linear)": CalibratedClassifierCV(
            SVC(
                kernel="linear",
                C=0.6,
                random_state=RANDOM_STATE,
            ),
            ensemble=False,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def train_and_benchmark(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Train all candidate models, benchmark them, and persist the SVC pipeline."""
    df, resolved_path = load_dataset(dataset_path)
    cleaned_texts = clean_corpus(df["text"].tolist())

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        cleaned_texts,
        df["label"].to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"].to_numpy(),
    )

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = _build_models()
    results: List[Dict[str, Any]] = []
    svc_model = None

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "false_positive_rate": round(_compute_cyberbullying_fpr(y_test, y_pred), 4),
        }
        results.append(metrics)

        if name == "SVC (Linear)":
            svc_model = clf
            svc_cm = confusion_matrix(y_test, y_pred, labels=CATEGORIES).tolist()
            svc_report = classification_report(
                y_test, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0
            )

    results.sort(key=lambda r: (r["accuracy"], -r["false_positive_rate"]), reverse=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(svc_model, SVC_MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    class_counts = df["label"].value_counts().reindex(CATEGORIES, fill_value=0).to_dict()
    report_payload = {
        "dataset_path": str(resolved_path),
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train_text)),
        "test_samples": int(len(X_test_text)),
        "categories": CATEGORIES,
        "class_distribution": {k: int(v) for k, v in class_counts.items()},
        "benchmarks": results,
        "svc_confusion_matrix": svc_cm,
        "svc_classification_report": svc_report,
    }

    with open(BENCHMARK_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark cyberbullying classifiers.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional path to a CSV dataset.")
    args = parser.parse_args()

    report = train_and_benchmark(args.dataset)
    print(f"Dataset: {report['dataset_path']} ({report['total_samples']} rows)")
    for row in report["benchmarks"]:
        print(
            f"{row['model']:25s} | Acc: {row['accuracy']:.4f} | "
            f"F1: {row['f1_score']:.4f} | FPR: {row['false_positive_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
