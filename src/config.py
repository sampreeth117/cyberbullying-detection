"""Central configuration for the Cyberbullying Detection & Classification project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_DATASET_PATH = DATA_DIR / "cyberbullying_tweets.csv"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_cyberbullying.csv"

SVC_MODEL_PATH = MODELS_DIR / "svc_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
BENCHMARK_METRICS_PATH = MODELS_DIR / "benchmark_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

CATEGORIES = [
    "not_cyberbullying",
    "gender",
    "religion",
    "age",
    "ethnicity",
    "other_cyberbullying",
]

CATEGORY_DISPLAY_NAMES = {
    "not_cyberbullying": "Not Cyberbullying",
    "gender": "Gender-Based",
    "religion": "Religion-Based",
    "age": "Age-Based",
    "ethnicity": "Ethnicity-Based",
    "other_cyberbullying": "Other Cyberbullying",
}

TFIDF_PARAMS = {
    "max_features": 20000,
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "min_df": 1,
}
