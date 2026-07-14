from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from class_aware_analysis import (
    class_aware_interpretability_summary,
    class_aware_summary,
    class_aware_vs_original_summary,
    generate_class_aware_figures,
)
from config import PROJECT_ROOT
from logging_utils import setup_logger
from statistical_tests import class_aware_wilcoxon_tests, paired_wilcoxon_tests, select_best_entropy_by_validation
from utils import ensure_dir, load_json


METRICS = ["auc", "f1", "accuracy", "balanced_accuracy", "precision", "recall", "average_precision", "loss"]
ORIGINAL_MAP = {"attention_mil": "attention_mil_original", "hopfield_pooling": "hopfield_pooling_original"}


def load_experiment_records(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(results_dir.glob("*/*/*/final_metrics.json")):
        config_path = metrics_path.with_name("config.json")
        metrics = load_json(metrics_path)
        config = load_json(config_path) if config_path.exists() else {}
        hparams = config.pop("hparams", {}) if isinstance(config.get("hparams"), dict) else {}
        rows.append({**config, **hparams, **metrics, "experiment_dir": str(metrics_path.parent)})
    return pd.DataFrame(rows)


def mean_std_table(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame()
    keys = ["dataset", "method", "lambda_entropy", "entropy_mode"]
    keys.extend(
        key for key in ["num_class_queries", "use_margin_loss", "use_diversity_loss", "classifier_mode"]
        if key in records.columns
    )
    available_metrics = [metric for metric in METRICS if metric in records]
    rows = []
    for group_key, group in records.groupby(keys, dropna=False):
        row = dict(zip(keys, group_key))
        row["n_runs"] = int(group["seed"].nunique())
        for metric in available_metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            mean = values.mean() if len(values) else np.nan
            std = values.std(ddof=1) if len(values) > 1 else np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_mean_std"] = f"{mean:.4f} ± {std:.4f}" if np.isfinite(std) else (f"{mean:.4f}" if np.isfinite(mean) else "")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys, na_position="first").reset_index(drop=True)


def paired_delta(records: pd.DataFrame, method: str, baseline: str, metric: str) -> pd.Series:
    a = records[records["method"] == method][["dataset", "seed", metric]].rename(columns={metric: "a"})
    b = records[records["method"] == baseline][["dataset", "seed", metric]].rename(columns={metric: "b"})
    merged = a.merge(b, on=["dataset", "seed"], validate="one_to_one")
    return merged["a"] - merged["b"]


def threshold_summary(records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("attention_mil_threshold_calibrated", "attention_mil_original"),
        ("hopfield_pooling_threshold_calibrated", "hopfield_pooling_original"),
        ("hopfield_pooling_class_aware_k1_threshold_calibrated", "hopfield_pooling_class_aware_k1"),
        ("hopfield_pooling_class_aware_k2_threshold_calibrated", "hopfield_pooling_class_aware_k2"),
        ("hopfield_pooling_class_aware_k4_threshold_calibrated", "hopfield_pooling_class_aware_k4"),
    ]
    for calibrated, original in pairs:
        a = records[records["method"] == calibrated]
        b = records[records["method"] == original]
        for dataset in sorted(a["dataset"].unique()) if not a.empty else []:
            merged = a[a["dataset"] == dataset].merge(
                b[b["dataset"] == dataset], on=["dataset", "seed"], suffixes=("_calibrated", "_original"), validate="one_to_one"
            )
            if merged.empty:
                continue
            row = {"dataset": dataset, "method": calibrated, "baseline": original, "n_pairs": len(merged)}
            for column in ["threshold_used", "f1", "accuracy", "balanced_accuracy", "precision", "recall"]:
                values = merged[f"{column}_calibrated"]
                row[f"{column}_mean"] = values.mean()
                row[f"{column}_std"] = values.std(ddof=1)
                if column != "threshold_used":
                    delta = values - merged[f"{column}_original"]
                    row[f"{column}_delta_mean"] = delta.mean()
                    row[f"{column}_delta_std"] = delta.std(ddof=1)
            rows.append(row)
    columns = ["dataset", "method", "baseline", "n_pairs", "threshold_used_mean", "threshold_used_std"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def beta_summary(records: pd.DataFrame) -> pd.DataFrame:
    subset = records[records["method"] == "hopfield_pooling_learnable_beta"]
    rows = []
    for dataset, group in subset.groupby("dataset"):
        row = {"dataset": dataset, "n_runs": group["seed"].nunique()}
        for column in ["beta_initial", "beta_final", "beta_last_epoch", "auc", "f1"]:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            row[f"{column}_mean"] = values.mean()
            row[f"{column}_std"] = values.std(ddof=1)
        baseline = records[(records["method"] == "hopfield_pooling_original") & (records["dataset"] == dataset)]
        paired = group[["seed", "auc", "f1"]].merge(baseline[["seed", "auc", "f1"]], on="seed", suffixes=("", "_baseline"))
        for metric in ["auc", "f1"]:
            row[f"{metric}_delta_mean"] = (paired[metric] - paired[f"{metric}_baseline"]).mean() if not paired.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dataset", "n_runs", "beta_initial_mean", "beta_final_mean"])


def entropy_summary(records: pd.DataFrame) -> pd.DataFrame:
    subset = records[records["method"] == "hopfield_pooling_entropy_regularized"]
    rows = []
    baseline = records[records["method"] == "hopfield_pooling_original"]
    for keys, group in subset.groupby(["dataset", "lambda_entropy", "entropy_mode"], dropna=False):
        dataset, lambda_entropy, entropy_mode = keys
        row = {"dataset": dataset, "lambda_entropy": lambda_entropy, "entropy_mode": entropy_mode, "n_runs": group["seed"].nunique()}
        for metric in ["auc", "f1", "attention_entropy_mean", "max_attention_mean", "k90_mean", "k90_ratio_mean"]:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
        paired = group[["seed", "auc", "f1"]].merge(
            baseline[baseline["dataset"] == dataset][["seed", "auc", "f1"]], on="seed", suffixes=("", "_baseline")
        )
        for metric in ["auc", "f1"]:
            row[f"{metric}_delta_mean"] = (paired[metric] - paired[f"{metric}_baseline"]).mean() if not paired.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dataset", "lambda_entropy", "entropy_mode", "n_runs"])


def artigo2_comparison(records: pd.DataFrame, artigo2_results_dir: Path) -> pd.DataFrame:
    old_tables = artigo2_results_dir.parent / "analysis_outputs" / "tables"
    old_path = old_tables / "best_results_by_dataset_method.csv"
    old_direct_path = old_tables / "comparison_hopfield_vs_attention.csv"
    old_hparams_path = old_tables / "hopfield_best_hyperparameters.csv"
    rows = []
    old_hparams = pd.read_csv(old_hparams_path) if old_hparams_path.exists() else pd.DataFrame()
    if old_path.exists():
        old = pd.read_csv(old_path)
        for item in old.itertuples(index=False):
            new_method = ORIGINAL_MAP.get(item.method)
            if new_method is None:
                continue
            new = records[(records["dataset"] == item.dataset) & (records["method"] == new_method)]
            for metric in ["auc", "f1", "accuracy", "balanced_accuracy"]:
                values = pd.to_numeric(new.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
                old_value = getattr(item, metric, np.nan)
                hparam_note = ""
                if item.method == "hopfield_pooling" and not old_hparams.empty:
                    hp = old_hparams[old_hparams["dataset"] == item.dataset]
                    if not hp.empty:
                        hparam_note = f" Hopfield source: heads={hp.iloc[0].get('num_heads')}, scaling={hp.iloc[0].get('scaling')}."
                rows.append(
                    {"dataset": item.dataset, "comparison": f"artigo2_{item.method} vs artigo3_{new_method}", "metric": metric,
                     "method_a": f"artigo3_{new_method}", "method_b": f"artigo2_{item.method}",
                     "mean_method_a": values.mean() if len(values) else np.nan, "std_method_a": values.std(ddof=1) if len(values) > 1 else np.nan,
                     "mean_method_b": old_value, "std_method_b": np.nan,
                     "mean_difference": values.mean() - old_value if len(values) and pd.notna(old_value) else np.nan,
                     "note": "Artigo 2 is a validation-selected point estimate; Artigo 3 is mean across seeds." + hparam_note}
                )
    if old_direct_path.exists():
        old_direct = pd.read_csv(old_direct_path)
        hop = records[records["method"] == "hopfield_pooling_original"]
        attention = records[records["method"] == "attention_mil_original"]
        old_columns = {
            "auc": "auc_difference_hopfield_minus_attention",
            "f1": "f1_difference",
            "accuracy": "accuracy_difference",
        }
        for item in old_direct.itertuples(index=False):
            paired = hop[hop["dataset"] == item.dataset].merge(
                attention[attention["dataset"] == item.dataset], on=["dataset", "seed"], suffixes=("_hop", "_attention")
            )
            for metric, old_column in old_columns.items():
                new_differences = paired[f"{metric}_hop"] - paired[f"{metric}_attention"] if not paired.empty else pd.Series(dtype=float)
                old_difference = getattr(item, old_column, np.nan)
                rows.append(
                    {"dataset": item.dataset, "comparison": "artigo2_vs_artigo3_hopfield_minus_attention", "metric": metric,
                     "method_a": "artigo3_hopfield_minus_attention", "method_b": "artigo2_hopfield_minus_attention",
                     "mean_method_a": new_differences.mean(), "std_method_a": new_differences.std(ddof=1),
                     "mean_method_b": old_difference, "std_method_b": np.nan,
                     "mean_difference": new_differences.mean() - old_difference if len(new_differences) and pd.notna(old_difference) else np.nan,
                     "note": "Direct Hopfield-Attention difference from both articles."}
                )
    selected_entropy, _ = select_best_entropy_by_validation(records)
    comparisons = [
        ("hopfield_pooling_original", "attention_mil_original", records),
        ("hopfield_pooling_threshold_calibrated", "hopfield_pooling_original", records),
        ("hopfield_pooling_learnable_beta", "hopfield_pooling_original", records),
        ("hopfield_pooling_entropy_regularized", "hopfield_pooling_original", selected_entropy),
    ]
    for method_a, method_b, source_a in comparisons:
        a = source_a[source_a["method"] == method_a]
        b = records[records["method"] == method_b]
        for dataset in sorted(set(a.get("dataset", [])) & set(b.get("dataset", []))):
            for metric in ["auc", "f1", "accuracy", "balanced_accuracy"]:
                paired = a[a["dataset"] == dataset][["seed", metric]].merge(
                    b[b["dataset"] == dataset][["seed", metric]], on="seed", suffixes=("_a", "_b"), validate="one_to_one"
                )
                rows.append(
                    {"dataset": dataset, "comparison": f"{method_a} vs {method_b}", "metric": metric,
                     "method_a": method_a, "method_b": method_b,
                     "mean_method_a": paired[f"{metric}_a"].mean(), "std_method_a": paired[f"{metric}_a"].std(ddof=1),
                     "mean_method_b": paired[f"{metric}_b"].mean(), "std_method_b": paired[f"{metric}_b"].std(ddof=1),
                     "mean_difference": (paired[f"{metric}_a"] - paired[f"{metric}_b"]).mean(), "note": "Paired by seed."}
                )
    return pd.DataFrame(rows)


def selected_for_plots(records: pd.DataFrame) -> pd.DataFrame:
    selected_entropy, _ = select_best_entropy_by_validation(records)
    return pd.concat([records[records["method"] != "hopfield_pooling_entropy_regularized"], selected_entropy], ignore_index=True)


def errorbar_metric(records: pd.DataFrame, metric: str, path: Path, title: str) -> None:
    if records.empty or metric not in records:
        return
    summary = records.groupby(["dataset", "method"])[metric].agg(["mean", "std"]).reset_index()
    datasets, methods = sorted(summary["dataset"].unique()), sorted(summary["method"].unique())
    x = np.arange(len(datasets)); width = 0.8 / max(len(methods), 1)
    plt.figure(figsize=(12, 5))
    for index, method in enumerate(methods):
        part = summary[summary["method"] == method].set_index("dataset").reindex(datasets)
        plt.bar(x - 0.4 + width / 2 + index * width, part["mean"], width, yerr=part["std"].fillna(0), capsize=3, label=method)
    plt.xticks(x, datasets); plt.ylabel(metric); plt.title(title); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_artigo2_vs_artigo3(comparison: pd.DataFrame, path: Path) -> None:
    data = comparison[(comparison["metric"] == "auc") & comparison["comparison"].str.contains(" vs artigo3_", regex=False)]
    if data.empty:
        return
    labels = data["dataset"] + "\n" + data["method_a"].str.replace("artigo3_", "", regex=False)
    x = np.arange(len(data)); width = 0.38
    plt.figure(figsize=(11, 5)); plt.bar(x-width/2, data["mean_method_b"], width, label="Artigo 2")
    plt.bar(x+width/2, data["mean_method_a"], width, yerr=data["std_method_a"].fillna(0), capsize=3, label="Artigo 3")
    plt.xticks(x, labels, rotation=35, ha="right"); plt.ylabel("AUC"); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_threshold_effect(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    pivot = summary.pivot(index="dataset", columns="method", values="f1_delta_mean")
    pivot.plot(kind="bar", figsize=(9, 4)); plt.axhline(0, color="black", linewidth=1); plt.ylabel("Paired F1 difference")
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_beta(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    plt.figure(figsize=(7, 4)); plt.errorbar(summary["dataset"], summary["beta_final_mean"], yerr=summary["beta_final_std"].fillna(0), fmt="o", capsize=4)
    plt.axhline(1.0, color="black", linestyle="--"); plt.ylabel("Learned beta"); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_entropy_performance(records: pd.DataFrame, path: Path) -> None:
    subset = records[records["method"].str.startswith("hopfield_pooling")].dropna(subset=["attention_entropy_mean"])
    if subset.empty:
        return
    plt.figure(figsize=(8, 4))
    for method, group in subset.groupby("method"):
        plt.scatter(group["attention_entropy_mean"], group["auc"], label=f"{method} AUC", alpha=.7)
        plt.scatter(group["attention_entropy_mean"], group["f1"], marker="x", label=f"{method} F1", alpha=.7)
    plt.xlabel("Mean association entropy"); plt.ylabel("Metric"); plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Artigo 3 MIL experiment results.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results_artigo3")
    parser.add_argument("--artigo2-results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "analysis_outputs_artigo3")
    return parser.parse_args()


def main() -> None:
    args = parse_args(); tables = ensure_dir(args.output_dir / "tables"); figures = ensure_dir(args.output_dir / "figures")
    logger = setup_logger("analyze_artigo3_results", args.output_dir / "analysis.log")
    records = load_experiment_records(args.results_dir)
    if records.empty:
        logger.warning("No Artigo 3 results found in %s", args.results_dir); return
    records.to_csv(tables / "all_experiment_records.csv", index=False)
    means = mean_std_table(records); means.to_csv(tables / "results_mean_std_by_dataset_method.csv", index=False)
    wilcoxon = paired_wilcoxon_tests(records); wilcoxon.to_csv(tables / "paired_wilcoxon_tests.csv", index=False)
    thresholds = threshold_summary(records); thresholds.to_csv(tables / "threshold_calibration_summary.csv", index=False)
    beta = beta_summary(records); beta.to_csv(tables / "learnable_beta_summary.csv", index=False)
    entropy = entropy_summary(records); entropy.to_csv(tables / "entropy_regularization_summary.csv", index=False)
    comparison = artigo2_comparison(records, args.artigo2_results_dir); comparison.to_csv(tables / "artigo2_vs_artigo3_summary.csv", index=False)
    class_summary = class_aware_summary(records); class_summary.to_csv(tables / "class_aware_summary.csv", index=False)
    class_vs_original = class_aware_vs_original_summary(records); class_vs_original.to_csv(tables / "class_aware_vs_original_summary.csv", index=False)
    class_interpretability = class_aware_interpretability_summary(records); class_interpretability.to_csv(tables / "class_aware_interpretability_summary.csv", index=False)
    class_wilcoxon = class_aware_wilcoxon_tests(records); class_wilcoxon.to_csv(tables / "class_aware_wilcoxon_tests.csv", index=False)
    plot_records = selected_for_plots(records)
    errorbar_metric(plot_records, "auc", figures / "auc_mean_std_by_dataset_method.png", "Mean AUC ± standard deviation")
    errorbar_metric(plot_records, "f1", figures / "f1_mean_std_by_dataset_method.png", "Mean F1 ± standard deviation")
    plot_artigo2_vs_artigo3(comparison, figures / "artigo2_vs_artigo3.png")
    plot_threshold_effect(thresholds, figures / "threshold_calibration_f1_effect.png")
    plot_beta(beta, figures / "learned_beta_by_dataset.png")
    errorbar_metric(plot_records.dropna(subset=["attention_entropy_mean"]), "attention_entropy_mean", figures / "attention_entropy_by_dataset_method.png", "Mean association entropy")
    errorbar_metric(plot_records.dropna(subset=["k90_ratio_mean"]), "k90_ratio_mean", figures / "k90_ratio_by_dataset_method.png", "Mean k90 ratio")
    plot_entropy_performance(plot_records, figures / "entropy_vs_auc_f1.png")
    class_figures = generate_class_aware_figures(records, figures, logger)
    logger.info(
        "Wrote %d records, %d summary rows, %d Wilcoxon rows and %d class-aware figures",
        len(records), len(means), len(wilcoxon) + len(class_wilcoxon), len(class_figures),
    )


if __name__ == "__main__":
    main()
