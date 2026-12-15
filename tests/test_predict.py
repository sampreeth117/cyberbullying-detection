"""Unit tests for cyberbullying prediction and edge cases."""

import pytest

from src.predict import CyberbullyingPredictor
from src.train import train_and_benchmark


@pytest.fixture(scope="module")
def predictor() -> CyberbullyingPredictor:
    train_and_benchmark()
    return CyberbullyingPredictor()


def test_predict_empty_raises_value_error(predictor: CyberbullyingPredictor):
    with pytest.raises(ValueError):
        predictor.predict("   ")


def test_predict_non_cyberbullying(predictor: CyberbullyingPredictor):
    res = predictor.predict("Great job on the presentation today, really impressive work!")
    assert res.label == "not_cyberbullying"
    assert res.is_cyberbullying is False
    assert 0.0 <= res.confidence <= 1.0


def test_predict_cyberbullying_category(predictor: CyberbullyingPredictor):
    res = predictor.predict("Shut up boomer, you're too old to understand technology.")
    assert res.is_cyberbullying is True
    assert res.label == "age"
    assert len(res.top_words) > 0


def test_predict_batch(predictor: CyberbullyingPredictor):
    outputs = predictor.predict_batch(["Happy birthday!", "Go back to your own country"])
    assert len(outputs) == 2
    assert outputs[0].label == "not_cyberbullying"
    assert outputs[1].is_cyberbullying is True
