"""Shared binary sentiment metrics for the baseline, Transformer and LLM."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_predictions(actual_labels, predicted_labels, languages):
    """Return overall and per-language scores, class reports and confusion matrices.

    Supply aligned 1-D sequences with integer labels 0 (Negative) and 1
    (Positive), and language codes en or ms. Unrepresented languages are omitted.
    Macro metrics weight both labels equally, using zero for undefined scores.
    Confusion matrices have actual rows and predicted columns, both ordered 0, 1.
    """
    actual = np.asarray(actual_labels)
    predicted = np.asarray(predicted_labels)
    language = np.asarray(languages)
    if actual.ndim != 1 or actual.size == 0 or actual.shape != predicted.shape or actual.shape != language.shape:
        raise ValueError("Provide three nonempty, aligned one-dimensional sequences.")
    if any(labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all()
           for labels in (actual, predicted)):
        raise ValueError("Actual and predicted labels must be integers 0 or 1.")
    if not np.isin(language, ["en", "ms"]).all():
        raise ValueError("Language codes must be en or ms.")

    masks = {"overall": np.ones(actual.size, dtype=bool), "en": language == "en", "ms": language == "ms"}
    results = {}
    for group, mask in masks.items():
        if not mask.any():
            continue
        truth, guesses = actual[mask], predicted[mask]
        report = classification_report(
            truth, guesses, labels=[0, 1], target_names=["Negative", "Positive"],
            output_dict=True, zero_division=0,
        )
        macro = report["macro avg"]
        results[group] = {
            "reviews": int(mask.sum()),
            "accuracy": float(accuracy_score(truth, guesses)),
            "macro_precision": float(macro["precision"]),
            "macro_recall": float(macro["recall"]),
            "macro_f1": float(macro["f1-score"]),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(truth, guesses, labels=[0, 1]).tolist(),
        }
    return results
