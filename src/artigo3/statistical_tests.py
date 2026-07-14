from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


TEST_METRICS = ["auc", "f1", "balanced_accuracy", "accuracy"]
COMPARISONS = [
    ("hopfield_pooling_original", "attention_mil_original"),
    ("hopfield_pooling_threshold_calibrated", "hopfield_pooling_original"),
    ("hopfield_pooling_learnable_beta", "hopfield_pooling_original"),
    ("hopfield_pooling_entropy_regularized", "hopfield_pooling_original"),
]
CLASS_AWARE_TEST_METRICS = ["auc", "f1", "balanced_accuracy", "accuracy", "average_precision"]
CLASS_AWARE_COMPARISONS = [
    ("hopfield_pooling_class_aware_k1", "hopfield_pooling_original"),
    ("hopfield_pooling_class_aware_k2", "hopfield_pooling_original"),
    ("hopfield_pooling_class_aware_k4", "hopfield_pooling_original"),
    ("hopfield_pooling_class_aware_k2_margin", "hopfield_pooling_class_aware_k2"),
    ("hopfield_pooling_class_aware_k2_margin_diversity", "hopfield_pooling_class_aware_k2_margin"),
    ("hopfield_pooling_class_aware_k2", "attention_mil_original"),
]


def select_best_entropy_by_validation(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    entropy = records[records["method"] == "hopfield_pooling_entropy_regularized"].copy()
    if entropy.empty:
        return entropy, pd.DataFrame()
    if "entropy_mode" in entropy and (entropy["entropy_mode"] == "minimize").any():
        entropy = entropy[entropy["entropy_mode"] == "minimize"].copy()
    candidates = (
        entropy.groupby(["dataset", "lambda_entropy", "entropy_mode"], dropna=False)
        .agg(val_auc_mean=("val_auc", "mean"), val_loss_mean=("val_loss", "mean"), n_seeds=("seed", "nunique"))
        .reset_index()
    )
    selected_rows = []
    selected_parts = []
    for dataset, group in candidates.groupby("dataset"):
        chosen = group.sort_values(
            ["val_auc_mean", "val_loss_mean", "lambda_entropy"],
            ascending=[False, True, True], na_position="last", kind="mergesort",
        ).iloc[0]
        selected_rows.append(chosen)
        mask = (
            (entropy["dataset"] == dataset)
            & np.isclose(entropy["lambda_entropy"].astype(float), float(chosen["lambda_entropy"]))
            & (entropy["entropy_mode"] == chosen["entropy_mode"])
        )
        selected_parts.append(entropy[mask])
    return pd.concat(selected_parts, ignore_index=True), pd.DataFrame(selected_rows).reset_index(drop=True)


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, str]:
    if len(a) < 2:
        return None, None, "insufficient_pairs"
    differences = a - b
    if np.allclose(differences, 0.0):
        return 0.0, 1.0, "all_zero_differences"
    try:
        result = wilcoxon(a, b, alternative="two-sided")
        return float(result.statistic), float(result.pvalue), "ok"
    except ValueError as exc:
        return None, None, f"wilcoxon_error:{exc}"


def paired_wilcoxon_for_comparisons(
    records: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    metrics: list[str],
    method_sources: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    method_sources = method_sources or {}
    for method_a, method_b in comparisons:
        source_a = method_sources.get(method_a, records)
        a = source_a[source_a["method"] == method_a]
        b = records[records["method"] == method_b]
        datasets = sorted(set(a.get("dataset", [])) | set(b.get("dataset", [])))
        scopes: list[tuple[str, pd.DataFrame, pd.DataFrame, list[str]]] = [
            (dataset, a[a["dataset"] == dataset], b[b["dataset"] == dataset], ["seed"])
            for dataset in datasets
        ]
        scopes.append(("ALL", a, b, ["dataset", "seed"]))
        for dataset_scope, scope_a, scope_b, keys in scopes:
            for metric in metrics:
                columns = keys + [metric]
                if metric not in scope_a or metric not in scope_b:
                    merged = pd.DataFrame(columns=keys + ["value_a", "value_b"])
                else:
                    merged = scope_a[columns].rename(columns={metric: "value_a"}).merge(
                        scope_b[columns].rename(columns={metric: "value_b"}), on=keys, how="inner", validate="one_to_one"
                    )
                    merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=["value_a", "value_b"])
                values_a = merged["value_a"].to_numpy(dtype=float) if not merged.empty else np.asarray([])
                values_b = merged["value_b"].to_numpy(dtype=float) if not merged.empty else np.asarray([])
                statistic, p_value, status = _safe_wilcoxon(values_a, values_b)
                rows.append(
                    {
                        "comparison": f"{method_a} vs {method_b}", "method_a": method_a, "method_b": method_b,
                        "dataset_scope": dataset_scope, "metric": metric, "n_pairs": len(values_a),
                        "mean_method_a": float(np.mean(values_a)) if len(values_a) else None,
                        "std_method_a": float(np.std(values_a, ddof=1)) if len(values_a) > 1 else None,
                        "mean_method_b": float(np.mean(values_b)) if len(values_b) else None,
                        "std_method_b": float(np.std(values_b, ddof=1)) if len(values_b) > 1 else None,
                        "mean_difference": float(np.mean(values_a - values_b)) if len(values_a) else None,
                        "wilcoxon_statistic": statistic, "p_value": p_value, "status": status,
                    }
                )
    return pd.DataFrame(rows)


def paired_wilcoxon_tests(records: pd.DataFrame) -> pd.DataFrame:
    entropy_selected, _ = select_best_entropy_by_validation(records)
    return paired_wilcoxon_for_comparisons(
        records,
        COMPARISONS,
        TEST_METRICS,
        {"hopfield_pooling_entropy_regularized": entropy_selected},
    )


def class_aware_wilcoxon_tests(records: pd.DataFrame) -> pd.DataFrame:
    return paired_wilcoxon_for_comparisons(records, CLASS_AWARE_COMPARISONS, CLASS_AWARE_TEST_METRICS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired Wilcoxon tests on a flattened Artigo 3 results CSV.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    paired_wilcoxon_tests(pd.read_csv(args.input)).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
