from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

import numpy as np
import pandas as pd

from metrics import binary_classification_metrics


@dataclass(frozen=True)
class ThresholdCalibrationResult:
    threshold: float
    search: pd.DataFrame


def calibrate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> ThresholdCalibrationResult:
    """Select threshold by F1, balanced accuracy, then the smallest threshold."""
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)
    rows = []
    for threshold in np.asarray(thresholds, dtype=float):
        metrics, _, _ = binary_classification_metrics(y_true, y_prob, float(threshold))
        rows.append(
            {
                "threshold": float(round(threshold, 10)),
                "f1": metrics["f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
            }
        )
    if not rows:
        raise ValueError("At least one candidate threshold is required")
    search = pd.DataFrame(rows).sort_values(
        ["f1", "balanced_accuracy", "threshold"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ThresholdCalibrationResult(float(search.iloc[0]["threshold"]), search.reset_index(drop=True))
