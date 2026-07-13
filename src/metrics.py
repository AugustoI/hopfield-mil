from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics: dict[str, Any] = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["error"] = float(1.0 - metrics["accuracy"])
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    metrics["average_precision"] = float(average_precision_score(y_true, y_prob))

    if np.unique(y_true).size == 2:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["log_loss"] = float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7)))
    else:
        metrics["auc"] = None
        metrics["log_loss"] = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    return metrics, cm, report


def confusion_matrix_frame(cm: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])


def classification_report_frame(report: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "class"})


def normalize_attention(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float).reshape(-1)
    weights = weights[np.isfinite(weights)]
    if weights.size == 0:
        return weights
    weights = np.maximum(weights, 0.0)
    total = weights.sum()
    if total <= 0:
        return np.ones_like(weights) / weights.size
    return weights / total


def attention_summary(weights: np.ndarray | None) -> dict[str, Any]:
    if weights is None:
        return {
            "max_attention": None,
            "attention_entropy": None,
            "k90": None,
            "k90_ratio": None,
        }
    weights = normalize_attention(weights)
    if weights.size == 0:
        return {
            "max_attention": None,
            "attention_entropy": None,
            "k90": None,
            "k90_ratio": None,
        }
    entropy = float(-(weights * np.log(weights + 1e-12)).sum())
    sorted_weights = np.sort(weights)[::-1]
    k90 = int(np.searchsorted(np.cumsum(sorted_weights), 0.90, side="left") + 1)
    return {
        "max_attention": float(weights.max()),
        "attention_entropy": entropy,
        "k90": k90,
        "k90_ratio": float(k90 / weights.size),
    }


def aggregate_attention_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ["max_attention", "attention_entropy", "k90", "k90_ratio"]:
        values = []
        for row in rows:
            value = row.get(key)
            if value is None:
                continue
            try:
                if np.isnan(value):
                    continue
            except TypeError:
                pass
            values.append(value)
        result[f"{key}_mean"] = float(np.mean(values)) if values else None
    return result
