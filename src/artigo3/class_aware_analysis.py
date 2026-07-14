from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import attention_summary, normalize_attention


CLASS_AWARE_PREFIX = "hopfield_pooling_class_aware"
BASE_CLASS_AWARE_METHODS = [
    "hopfield_pooling_class_aware_k1",
    "hopfield_pooling_class_aware_k2",
    "hopfield_pooling_class_aware_k4",
    "hopfield_pooling_class_aware_k2_margin",
    "hopfield_pooling_class_aware_k2_margin_diversity",
]
QUERY_SWEEP_METHODS = [
    "hopfield_pooling_class_aware_k1",
    "hopfield_pooling_class_aware_k2",
    "hopfield_pooling_class_aware_k4",
]


def is_class_aware_method(method: Any) -> bool:
    return isinstance(method, str) and method.startswith(CLASS_AWARE_PREFIX)


def mean_query_attention(attention: np.ndarray | None) -> np.ndarray | None:
    if attention is None:
        return None
    values = np.asarray(attention, dtype=float)
    if values.ndim == 1:
        return normalize_attention(values)
    if values.ndim != 2 or values.shape[-1] == 0:
        return None
    return normalize_attention(values.mean(axis=0))


def attention_overlap(positive_attention: np.ndarray, negative_attention: np.ndarray) -> float:
    positive = mean_query_attention(positive_attention)
    negative = mean_query_attention(negative_attention)
    if positive is None or negative is None or positive.shape != negative.shape:
        raise ValueError("Positive and negative attentions must have matching non-empty shapes")
    return float(np.minimum(positive, negative).sum())


def class_aware_bag_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    if "positive_score" not in result:
        return []
    rows = []
    positive_attentions = result.get("positive_attention_weights", [])
    negative_attentions = result.get("negative_attention_weights", [])
    for index in range(len(result["y_true"])):
        positive = positive_attentions[index] if index < len(positive_attentions) else None
        negative = negative_attentions[index] if index < len(negative_attentions) else None
        positive_mean = mean_query_attention(positive)
        negative_mean = mean_query_attention(negative)
        positive_stats = attention_summary(positive_mean)
        negative_stats = attention_summary(negative_mean)
        rows.append(
            {
                "positive_score": float(result["positive_score"][index]),
                "negative_score": float(result["negative_score"][index]),
                "evidence_gap": float(result["evidence_gap"][index]),
                "positive_attention_entropy": positive_stats["attention_entropy"],
                "negative_attention_entropy": negative_stats["attention_entropy"],
                "positive_k90": positive_stats["k90"],
                "negative_k90": negative_stats["k90"],
                "positive_k90_ratio": positive_stats["k90_ratio"],
                "negative_k90_ratio": negative_stats["k90_ratio"],
                "positive_max_attention": positive_stats["max_attention"],
                "negative_max_attention": negative_stats["max_attention"],
                "pos_neg_attention_overlap": (
                    attention_overlap(positive, negative) if positive is not None and negative is not None else None
                ),
            }
        )
    return rows


def _finite_mean(values: Any) -> float | None:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else None


def aggregate_class_aware_metrics(result: dict[str, Any], bag_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if "positive_score" not in result:
        return {}
    labels = np.asarray(result["y_true"], dtype=int)
    gaps = np.asarray(result["evidence_gap"], dtype=float)
    metrics: dict[str, Any] = {
        "s_pos_mean": _finite_mean(result["positive_score"]),
        "s_neg_mean": _finite_mean(result["negative_score"]),
        "evidence_gap_mean": _finite_mean(gaps),
        "evidence_gap_std": float(np.std(gaps)) if gaps.size else None,
        "evidence_gap_pos_bags_mean": _finite_mean(gaps[labels == 1]),
        "evidence_gap_neg_bags_mean": _finite_mean(gaps[labels == 0]),
        "loss_margin": result.get("loss_margin"),
        "loss_diversity": result.get("loss_diversity"),
        "query_pos_intra_cosine_mean": result.get("query_pos_intra_cosine"),
        "query_neg_intra_cosine_mean": result.get("query_neg_intra_cosine"),
        "query_pos_neg_cosine_mean": result.get("query_pos_neg_cosine"),
    }
    for column in [
        "positive_attention_entropy", "negative_attention_entropy", "positive_k90", "negative_k90",
        "positive_k90_ratio", "negative_k90_ratio", "positive_max_attention", "negative_max_attention",
        "pos_neg_attention_overlap",
    ]:
        metrics[f"{column}_mean"] = _finite_mean([row.get(column) for row in bag_rows])
    return metrics


# Analysis/reporting functions are kept here so the main analyzer only orchestrates outputs.
SUMMARY_METRICS = ["auc", "f1", "balanced_accuracy", "accuracy", "average_precision"]
INTERPRETABILITY_METRICS = [
    "positive_attention_entropy_mean", "negative_attention_entropy_mean",
    "positive_k90_ratio_mean", "negative_k90_ratio_mean", "pos_neg_attention_overlap_mean",
    "evidence_gap_pos_bags_mean", "evidence_gap_neg_bags_mean",
    "query_pos_intra_cosine_mean", "query_neg_intra_cosine_mean", "query_pos_neg_cosine_mean",
]


def class_aware_summary(records: pd.DataFrame) -> pd.DataFrame:
    subset = records[records["method"].map(is_class_aware_method)].copy()
    keys = [
        "dataset", "method", "num_class_queries", "use_margin_loss", "use_diversity_loss",
        "classifier_mode", "margin_lambda", "diversity_lambda", "margin_value",
    ]
    for key in keys:
        if key not in subset:
            subset[key] = np.nan
    columns = keys + ["n_runs"] + [f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "std")]
    if subset.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for values, group in subset.groupby(keys, dropna=False):
        row = dict(zip(keys, values)); row["n_runs"] = int(group["seed"].nunique())
        for metric in SUMMARY_METRICS:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = numeric.mean()
            row[f"{metric}_std"] = numeric.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def class_aware_vs_original_summary(records: pd.DataFrame) -> pd.DataFrame:
    columns = ["dataset", "method", "baseline", "n_pairs"] + [f"delta_{metric}" for metric in ["auc", "f1", "balanced_accuracy", "accuracy"]]
    baseline = records[records["method"] == "hopfield_pooling_original"]
    rows = []
    for method in BASE_CLASS_AWARE_METHODS:
        variant = records[records["method"] == method]
        for dataset in sorted(set(variant.get("dataset", [])) & set(baseline.get("dataset", []))):
            merged = variant[variant["dataset"] == dataset].merge(
                baseline[baseline["dataset"] == dataset], on=["dataset", "seed"], suffixes=("_a", "_b"), validate="one_to_one"
            )
            row = {"dataset": dataset, "method": method, "baseline": "hopfield_pooling_original", "n_pairs": len(merged)}
            for metric in ["auc", "f1", "balanced_accuracy", "accuracy"]:
                row[f"delta_{metric}"] = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).mean() if not merged.empty else np.nan
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def class_aware_interpretability_summary(records: pd.DataFrame) -> pd.DataFrame:
    subset = records[records["method"].map(is_class_aware_method)].copy()
    keys = [
        "dataset", "method", "num_class_queries", "use_margin_loss", "use_diversity_loss",
        "classifier_mode", "margin_lambda", "diversity_lambda", "margin_value",
    ]
    for key in keys:
        if key not in subset:
            subset[key] = np.nan
    columns = keys + ["n_runs"]
    for metric in INTERPRETABILITY_METRICS:
        columns.extend([metric, metric.replace("_mean", "_std")])
    if subset.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for values, group in subset.groupby(keys, dropna=False):
        row = dict(zip(keys, values)); row["n_runs"] = int(group["seed"].nunique())
        for metric in INTERPRETABILITY_METRICS:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[metric] = numeric.mean()
            row[metric.replace("_mean", "_std")] = numeric.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _errorbar_methods(records: pd.DataFrame, metric: str, methods: list[str], path: Path, ylabel: str) -> bool:
    subset = records[records["method"].isin(methods)]
    if subset.empty:
        return False
    summary = subset.groupby(["dataset", "method"])[metric].agg(["mean", "std"]).reset_index()
    datasets = sorted(summary["dataset"].unique()); x = np.arange(len(datasets)); width = .8 / len(methods)
    plt.figure(figsize=(11, 5))
    for index, method in enumerate(methods):
        part = summary[summary["method"] == method].set_index("dataset").reindex(datasets)
        if part["mean"].notna().any():
            plt.bar(x - .4 + width / 2 + index * width, part["mean"], width, yerr=part["std"].fillna(0), capsize=3, label=method)
    plt.xticks(x, datasets); plt.ylabel(ylabel); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
    return True


def _query_effect(records: pd.DataFrame, metric: str, path: Path) -> bool:
    subset = records[records["method"].isin(QUERY_SWEEP_METHODS)]
    if subset.empty:
        return False
    summary = subset.groupby(["dataset", "num_class_queries"])[metric].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(8, 5))
    for dataset, group in summary.groupby("dataset"):
        group = group.sort_values("num_class_queries")
        plt.errorbar(group["num_class_queries"], group["mean"], yerr=group["std"].fillna(0), marker="o", capsize=3, label=dataset)
    plt.xticks([1, 2, 4]); plt.xlabel("Queries per class (K)"); plt.ylabel(metric); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
    return True


def generate_class_aware_figures(records: pd.DataFrame, figures_dir: Path, logger: logging.Logger) -> list[Path]:
    created: list[Path] = []
    subset = records[records["method"].map(is_class_aware_method)].copy()
    if subset.empty:
        logger.warning("No class-aware records; class-aware figures were omitted")
        return created
    comparison_methods = ["hopfield_pooling_original", *QUERY_SWEEP_METHODS]
    specs = [
        ("auc", "class_aware_auc_mean_std_by_dataset.png", "AUC"),
        ("f1", "class_aware_f1_mean_std_by_dataset.png", "F1"),
    ]
    for metric, name, label in specs:
        path = figures_dir / name
        if _errorbar_methods(records, metric, comparison_methods, path, label): created.append(path)
    for metric, name in [("auc", "class_aware_num_queries_effect_auc.png"), ("f1", "class_aware_num_queries_effect_f1.png")]:
        path = figures_dir / name
        if _query_effect(records, metric, path): created.append(path)

    def grouped_two(columns: list[str], labels: list[str], name: str, ylabel: str) -> None:
        label_map = dict(zip(columns, labels))
        available = [column for column in columns if column in subset and subset[column].notna().any()]
        if not available:
            logger.warning("Omitting %s: no data", name); return
        summary = subset.groupby("dataset")[available].mean()
        summary.columns = [label_map[column] for column in available]
        summary.plot(kind="bar", figsize=(9, 5)); plt.ylabel(ylabel); plt.tight_layout()
        path = figures_dir / name; plt.savefig(path, dpi=200); plt.close(); created.append(path)

    grouped_two(["evidence_gap_pos_bags_mean", "evidence_gap_neg_bags_mean"], ["positive bags", "negative bags"], "class_aware_evidence_gap_by_dataset.png", "Evidence gap")
    grouped_two(["positive_attention_entropy_mean", "negative_attention_entropy_mean"], ["positive attention", "negative attention"], "class_aware_positive_negative_entropy.png", "Entropy")
    grouped_two(["pos_neg_attention_overlap_mean"], ["overlap"], "class_aware_pos_neg_attention_overlap.png", "Attention overlap")
    grouped_two(["query_pos_intra_cosine_mean", "query_neg_intra_cosine_mean", "query_pos_neg_cosine_mean"], ["positive intra", "negative intra", "positive-negative"], "class_aware_query_cosine_similarity.png", "Cosine similarity")
    return created
