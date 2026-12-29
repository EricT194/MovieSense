"""Predict sentiment for one English or Malay movie review."""

from functools import cache
from math import exp
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

import joblib

from .preprocessing import clean_text


_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "baseline_pipeline.joblib"
_LOAD_LOCK = Lock()
_SENTIMENT = ("Negative", "Positive")


@cache
def _load_model():
    pipeline = joblib.load(_MODEL_PATH)
    if pipeline.classes_.tolist() != [0, 1]:
        raise ValueError("The baseline pipeline must use class order [0, 1].")
    return pipeline


def predict_sentiment(review: str) -> dict[str, int | float | str]:
    """Return label, sentiment, two uncalibrated probabilities, and latency_ms.

    The timer includes shared cleaning, pipeline scoring and probability
    conversion. It excludes lazy model loading and cache lookup. The same
    bilingual pipeline works without a language argument.

    Raises TypeError for non-string input and ValueError if cleaning yields
    empty text.
    """
    if not isinstance(review, str):
        raise TypeError("A movie review must be a string.")
    start = perf_counter_ns()
    text = clean_text(review)
    cleaning_ns = perf_counter_ns() - start
    if not text:
        raise ValueError("Enter a movie review with nonblank text.")

    with _LOAD_LOCK:
        pipeline = _load_model()

    start = perf_counter_ns()
    # Binary Logistic Regression uses zero as the decision boundary. The
    # stable sigmoid yields the positive probability from this same score.
    score = float(pipeline.decision_function([text])[0])
    label = int(score > 0)
    if score >= 0:
        probability_positive = 1 / (1 + exp(-score))
    else:
        odds = exp(score)
        probability_positive = odds / (1 + odds)
    probability_negative = 1 - probability_positive
    latency_ms = (cleaning_ns + perf_counter_ns() - start) / 1_000_000
    return {
        "label": label,
        "sentiment": _SENTIMENT[label],
        "probability_negative": probability_negative,
        "probability_positive": probability_positive,
        "latency_ms": latency_ms,
    }
