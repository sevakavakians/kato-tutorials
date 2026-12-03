"""Scoring a predictor that is allowed to say "I don't know".

Three numbers describe such a predictor, and the lessons always report them
together:

* **coverage**: the share of test rows that got an answer;
* **precision when answered**: of the rows that got an answer, the share right;
* **accuracy**: of all test rows, the share answered *and* right.

An abstention (``None``) is never counted as correct, and it is never hidden:
``accuracy = coverage * precision_when_answered``.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence


def selective_scores(y_true: Sequence[Any], y_pred: Sequence[Any]) -> dict:
    """Coverage, precision when answered, and accuracy. ``None`` means no answer."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    n = len(y_true)
    answered = sum(p is not None for p in y_pred)
    correct = sum(p is not None and p == t for p, t in zip(y_pred, y_true))
    return {
        "n": n,
        "answered": answered,
        "abstained": n - answered,
        "correct": correct,
        "wrong": answered - correct,
        "coverage": answered / n if n else float("nan"),
        "precision_when_answered": correct / answered if answered else float("nan"),
        "accuracy": correct / n if n else float("nan"),
    }


def per_class(y_true: Sequence[Any], y_pred: Sequence[Any], labels: Iterable[Any] | None = None) -> list[dict]:
    """Precision, recall and F1 for each class, with abstentions listed apart."""
    labels = list(labels) if labels is not None else sorted({*y_true})
    rows = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p is not None and p != label for t, p in zip(y_true, y_pred))
        unanswered = sum(t == label and p is None for t, p in zip(y_true, y_pred))
        support = tp + fn + unanswered
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / support if support else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        rows.append({
            "class": label, "support": support, "tp": tp, "fp": fp, "fn": fn,
            "abstained": unanswered, "precision": precision, "recall": recall, "f1": f1,
        })
    return rows
