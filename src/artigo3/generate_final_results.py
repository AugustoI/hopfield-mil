"""Generate the compact set of tables and figures used in the final paper.

Run from the project root with::

    PYTHONPATH=src python -u src/generate_final_results.py --project-root .

The script only reads the experiment and analysis directories.  Every generated
artifact is written below ``final_results`` (or ``--output-dir``).
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_artigo3_results import load_experiment_records
from class_aware_analysis import BASE_CLASS_AWARE_METHODS, QUERY_SWEEP_METHODS
from statistical_tests import paired_wilcoxon_for_comparisons, select_best_entropy_by_validation


LOGGER = logging.getLogger("generate_final_results")

BASELINES = ["attention_mil_original", "hopfield_pooling_original"]
MAIN_METRICS = ["auc", "f1", "balanced_accuracy"]
REPEATED_METRICS = ["auc", "f1", "accuracy", "balanced_accuracy"]
RANKING_METRICS = ["auc", "f1", "balanced_accuracy", "average_precision"]
INTERPRETABILITY_METRICS = [
    "evidence_gap_pos_bags_mean",
    "evidence_gap_neg_bags_mean",
    "positive_attention_entropy_mean",
    "negative_attention_entropy_mean",
    "positive_k90_ratio_mean",
    "negative_k90_ratio_mean",
    "pos_neg_attention_overlap_mean",
    "query_pos_intra_cosine_mean",
    "query_neg_intra_cosine_mean",
    "query_pos_neg_cosine_mean",
]

METHOD_LABELS = {
    "attention_mil_original": "AttentionMIL",
    "hopfield_pooling_original": "HopfieldPooling",
    "hopfield_pooling_threshold_calibrated": "Hopfield + threshold",
    "hopfield_pooling_learnable_beta": "Hopfield + learnable beta",
    "hopfield_pooling_entropy_regularized": "Hopfield + entropy",
    "hopfield_pooling_class_aware_k1": "Class-aware K=1",
    "hopfield_pooling_class_aware_k2": "Class-aware K=2",
    "hopfield_pooling_class_aware_k4": "Class-aware K=4",
    "hopfield_pooling_class_aware_k2_margin": "Class-aware K=2 + margin",
    "hopfield_pooling_class_aware_k2_margin_diversity": "Class-aware K=2 + margin + diversity",
    "best_class_aware": "Best Class-Aware",
}

TABLE_DESCRIPTIONS = {
    "01_selected_baseline_configurations": "Validation-selected preliminary baseline configurations and test performance.",
    "02_baseline_selection_and_repeated_evaluation": "Preliminary point estimates and repeated 10-seed baseline evaluation.",
    "03_incremental_improvements_summary": "Effects of threshold calibration, learnable beta, and entropy regularization.",
    "04_best_class_aware_vs_baselines": "Best class-aware variant per dataset compared with the original baselines.",
    "05_class_aware_evidence_behavior": "Evidence-retrieval behavior of the best class-aware variant per dataset.",
    "06_overall_best_methods_by_dataset": "Best and second-best methods for each dataset and main metric.",
    "07_main_paired_comparisons": "Main seed-paired Wilcoxon comparisons.",
}


def ensure_output_dirs(output_dir: Path) -> tuple[Path, Path, Path]:
    """Create and return table, LaTeX-table, and figure directories."""
    tables = output_dir / "tables"
    latex = output_dir / "latex_tables"
    figures = output_dir / "figures"
    for directory in (output_dir, tables, latex, figures):
        directory.mkdir(parents=True, exist_ok=True)
    return tables, latex, figures


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Could not read %s: %s", path, exc)
        return {}


def _resolve_under(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def load_artigo2_best_results(analysis_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load preliminary selected results and optional Hopfield hyperparameters."""
    tables_dir = analysis_dir / "tables"
    best_path = tables_dir / "best_results_by_dataset_method.csv"
    hparams_path = tables_dir / "hopfield_best_hyperparameters.csv"
    if not best_path.exists():
        LOGGER.warning("Preliminary baseline table not found: %s", best_path)
        best = pd.DataFrame()
    else:
        best = pd.read_csv(best_path)
    if not hparams_path.exists():
        LOGGER.warning("Hopfield hyperparameter table not found: %s", hparams_path)
        hparams = pd.DataFrame()
    else:
        hparams = pd.read_csv(hparams_path)
    return best, hparams


def load_artigo3_records(results_dir: Path) -> pd.DataFrame:
    """Load and flatten repeated experiment records."""
    if not results_dir.exists():
        LOGGER.warning("Repeated-results directory not found: %s", results_dir)
        return pd.DataFrame()
    records = load_experiment_records(results_dir)
    if records.empty:
        LOGGER.warning("No final_metrics.json files found below %s", results_dir)
    return records


def format_mean_std(mean: Any, std: Any) -> str:
    """Format a mean and sample standard deviation for paper tables."""
    mean_value = pd.to_numeric(pd.Series([mean]), errors="coerce").iloc[0]
    std_value = pd.to_numeric(pd.Series([std]), errors="coerce").iloc[0]
    if pd.isna(mean_value):
        return ""
    if pd.isna(std_value):
        return f"{float(mean_value):.4f}"
    return f"{float(mean_value):.4f} ± {float(std_value):.4f}"


def _numeric(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def _mean_std(group: pd.DataFrame, metric: str) -> tuple[float, float]:
    values = _numeric(group[metric] if metric in group else None)
    mean = float(values.mean()) if len(values) else np.nan
    std = float(values.std(ddof=1)) if len(values) > 1 else np.nan
    return mean, std


def paired_summary(method: pd.DataFrame, baseline: pd.DataFrame, metric: str) -> dict[str, float | int]:
    """Return seed-paired means and deltas for one dataset and metric."""
    if metric not in method or metric not in baseline or "seed" not in method or "seed" not in baseline:
        return {"n_pairs": 0, "mean_method": np.nan, "mean_baseline": np.nan, "delta_mean": np.nan, "delta_std": np.nan}
    left = method.groupby("seed", as_index=False)[metric].mean().rename(columns={metric: "method"})
    right = baseline.groupby("seed", as_index=False)[metric].mean().rename(columns={metric: "baseline"})
    merged = left.merge(right, on="seed", how="inner").dropna(subset=["method", "baseline"])
    delta = merged["method"] - merged["baseline"]
    return {
        "n_pairs": int(len(merged)),
        "mean_method": float(merged["method"].mean()) if len(merged) else np.nan,
        "mean_baseline": float(merged["baseline"].mean()) if len(merged) else np.nan,
        "delta_mean": float(delta.mean()) if len(delta) else np.nan,
        "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else np.nan,
    }


def _preliminary_method_name(method: Any) -> str:
    return {
        "attention_mil": "attention_mil_original",
        "hopfield_pooling": "hopfield_pooling_original",
    }.get(str(method), str(method))


def _source_method_name(method: Any) -> str:
    return {
        "attention_mil_original": "attention_mil",
        "hopfield_pooling_original": "hopfield_pooling",
    }.get(str(method), str(method))


def _selected_experiment_data(
    artigo2_results_dir: Path, method: str, dataset: str, config_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    experiment_dir = artigo2_results_dir / _source_method_name(method) / dataset / config_id
    config = _read_json(experiment_dir / "config.json")
    metrics = _read_json(experiment_dir / "final_metrics.json")
    hparams = config.get("hparams")
    if isinstance(hparams, dict):
        config = {**config, **hparams}
    return config, metrics


def build_selected_baseline_table(
    best: pd.DataFrame, hopfield_hparams: pd.DataFrame, artigo2_results_dir: Path
) -> pd.DataFrame:
    columns = [
        "dataset", "method", "best_config", "seed", "hidden_dim", "dropout", "learning_rate",
        "attention_dim", "gated_attention", "num_heads", "num_queries", "update_steps", "scaling",
        "val_auc", "val_loss", "test_auc", "test_f1", "test_accuracy", "test_balanced_accuracy",
    ]
    if best.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    for item in best.to_dict("records"):
        method = _preliminary_method_name(item.get("method"))
        dataset = str(item.get("dataset", ""))
        config_id = str(item.get("best_config", ""))
        config, metrics = _selected_experiment_data(artigo2_results_dir, method, dataset, config_id)
        hp: dict[str, Any] = {}
        if method == "hopfield_pooling_original" and not hopfield_hparams.empty and "dataset" in hopfield_hparams:
            match = hopfield_hparams[hopfield_hparams["dataset"].astype(str) == dataset]
            if not match.empty:
                hp = match.iloc[0].to_dict()
        row: dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "best_config": config_id,
            "seed": item.get("seed", config.get("seed", metrics.get("seed"))),
        }
        for name in [
            "hidden_dim", "dropout", "learning_rate", "attention_dim", "gated_attention",
            "num_heads", "num_queries", "update_steps", "scaling",
        ]:
            row[name] = config.get(name, hp.get(name, item.get(name)))
        row["val_auc"] = metrics.get("val_auc", item.get("val_auc"))
        row["val_loss"] = metrics.get("val_loss", item.get("val_loss"))
        for metric in ["auc", "f1", "accuracy", "balanced_accuracy"]:
            row[f"test_{metric}"] = item.get(metric, metrics.get(metric))
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values(["dataset", "method"]).reset_index(drop=True)


def build_baseline_repeated_table(selected: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset", "metric", "artigo2_attention", "artigo2_hopfield",
        "artigo2_delta_hopfield_minus_attention", "artigo3_attention_mean_std",
        "artigo3_hopfield_mean_std", "artigo3_delta_mean", "artigo3_delta_std", "n_seeds",
    ]
    if selected.empty and records.empty:
        return pd.DataFrame(columns=columns)
    datasets = sorted(set(selected.get("dataset", [])) | set(records.get("dataset", [])))
    rows = []
    for dataset in datasets:
        preliminary = selected[selected["dataset"] == dataset] if not selected.empty else pd.DataFrame()
        repeated = records[records["dataset"] == dataset] if not records.empty and "dataset" in records else pd.DataFrame()
        attention = repeated[repeated["method"] == BASELINES[0]] if not repeated.empty else pd.DataFrame()
        hopfield = repeated[repeated["method"] == BASELINES[1]] if not repeated.empty else pd.DataFrame()
        for metric in REPEATED_METRICS:
            def preliminary_value(method: str) -> float:
                match = preliminary[preliminary["method"] == method]
                column = f"test_{metric}"
                return float(match.iloc[0][column]) if not match.empty and column in match and pd.notna(match.iloc[0][column]) else np.nan

            old_attention = preliminary_value(BASELINES[0])
            old_hopfield = preliminary_value(BASELINES[1])
            attention_mean, attention_std = _mean_std(attention, metric)
            hopfield_mean, hopfield_std = _mean_std(hopfield, metric)
            paired = paired_summary(hopfield, attention, metric)
            rows.append({
                "dataset": dataset,
                "metric": metric,
                "artigo2_attention": old_attention,
                "artigo2_hopfield": old_hopfield,
                "artigo2_delta_hopfield_minus_attention": old_hopfield - old_attention,
                "artigo3_attention_mean_std": format_mean_std(attention_mean, attention_std),
                "artigo3_hopfield_mean_std": format_mean_std(hopfield_mean, hopfield_std),
                "artigo3_delta_mean": paired["delta_mean"],
                "artigo3_delta_std": paired["delta_std"],
                "n_seeds": paired["n_pairs"],
            })
    return pd.DataFrame(rows, columns=columns)


def build_incremental_improvements_table(
    records: pd.DataFrame, selected_entropy: pd.DataFrame, entropy_choices: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "dataset", "improvement", "selected_lambda_entropy", "entropy_mode", "threshold_mean",
        "beta_final_mean", "auc_mean_std", "f1_mean_std", "balanced_accuracy_mean_std",
        "delta_auc_mean", "delta_f1_mean", "delta_balanced_accuracy_mean",
        "attention_entropy_mean", "k90_ratio_mean", "n_pairs", "n_runs",
    ]
    if records.empty:
        return pd.DataFrame(columns=columns)
    specs = [
        ("hopfield_pooling_threshold_calibrated", "threshold_calibrated", records),
        ("hopfield_pooling_learnable_beta", "learnable_beta", records),
        ("hopfield_pooling_entropy_regularized", "entropy_regularized", selected_entropy),
    ]
    baseline_all = records[records["method"] == "hopfield_pooling_original"]
    rows = []
    for method_name, label, source in specs:
        if source.empty or "method" not in source:
            continue
        subset = source[source["method"] == method_name]
        for dataset, group in subset.groupby("dataset"):
            baseline = baseline_all[baseline_all["dataset"] == dataset]
            row: dict[str, Any] = {
                "dataset": dataset,
                "improvement": label,
                "selected_lambda_entropy": np.nan,
                "entropy_mode": "",
                "threshold_mean": (
                    _numeric(group.get("threshold_used")).mean()
                    if label == "threshold_calibrated" else np.nan
                ),
                "beta_final_mean": (
                    _numeric(group.get("beta_final")).mean()
                    if label == "learnable_beta" else np.nan
                ),
                "n_runs": int(group["seed"].nunique()) if "seed" in group else len(group),
            }
            if label == "entropy_regularized" and not entropy_choices.empty:
                choice = entropy_choices[entropy_choices["dataset"] == dataset]
                if not choice.empty:
                    row["selected_lambda_entropy"] = choice.iloc[0].get("lambda_entropy")
                    row["entropy_mode"] = choice.iloc[0].get("entropy_mode", "")
            pair_counts = []
            for metric in MAIN_METRICS:
                mean, std = _mean_std(group, metric)
                row[f"{metric}_mean_std"] = format_mean_std(mean, std)
                paired = paired_summary(group, baseline, metric)
                row[f"delta_{metric}_mean"] = paired["delta_mean"]
                pair_counts.append(int(paired["n_pairs"]))
            for metric in ["attention_entropy_mean", "k90_ratio_mean"]:
                mean, _ = _mean_std(group, metric)
                row[metric] = mean
            row["n_pairs"] = min(pair_counts) if pair_counts else 0
            rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values(["dataset", "improvement"]).reset_index(drop=True)


def select_best_class_aware_by_dataset(records: pd.DataFrame) -> pd.DataFrame:
    """Select one base class-aware variant per dataset using mean test AUC."""
    columns = ["dataset", "method", "auc_mean", "auc_std", "n_runs"]
    if records.empty or "method" not in records:
        return pd.DataFrame(columns=columns)
    subset = records[records["method"].isin(BASE_CLASS_AWARE_METHODS)]
    rows = []
    for (dataset, method), group in subset.groupby(["dataset", "method"]):
        mean, std = _mean_std(group, "auc")
        rows.append({"dataset": dataset, "method": method, "auc_mean": mean, "auc_std": std,
                     "n_runs": int(group["seed"].nunique()) if "seed" in group else len(group)})
    summary = pd.DataFrame(rows, columns=columns)
    if summary.empty:
        return summary
    summary = summary.sort_values(["dataset", "auc_mean", "method"], ascending=[True, False, True], na_position="last")
    return summary.groupby("dataset", as_index=False).first()[columns]


def _records_for_best_class_aware(records: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for item in selected.to_dict("records"):
        parts.append(records[(records["dataset"] == item["dataset"]) & (records["method"] == item["method"])])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=records.columns)


def build_best_class_aware_table(records: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset", "best_class_aware_method", "num_class_queries", "use_margin_loss", "use_diversity_loss",
        "class_aware_auc_mean_std", "hopfield_auc_mean_std", "attention_auc_mean_std",
        "delta_auc_vs_hopfield", "delta_auc_vs_attention", "class_aware_f1_mean_std",
        "hopfield_f1_mean_std", "attention_f1_mean_std", "delta_f1_vs_hopfield",
        "delta_f1_vs_attention", "class_aware_balanced_accuracy_mean_std",
        "delta_balanced_accuracy_vs_hopfield", "n_runs",
    ]
    if selected.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for item in selected.to_dict("records"):
        dataset, method = item["dataset"], item["method"]
        group = records[(records["dataset"] == dataset) & (records["method"] == method)]
        hopfield = records[(records["dataset"] == dataset) & (records["method"] == BASELINES[1])]
        attention = records[(records["dataset"] == dataset) & (records["method"] == BASELINES[0])]
        row: dict[str, Any] = {
            "dataset": dataset,
            "best_class_aware_method": method,
            "num_class_queries": group["num_class_queries"].dropna().iloc[0] if "num_class_queries" in group and group["num_class_queries"].notna().any() else np.nan,
            "use_margin_loss": group["use_margin_loss"].dropna().iloc[0] if "use_margin_loss" in group and group["use_margin_loss"].notna().any() else np.nan,
            "use_diversity_loss": group["use_diversity_loss"].dropna().iloc[0] if "use_diversity_loss" in group and group["use_diversity_loss"].notna().any() else np.nan,
            "n_runs": int(group["seed"].nunique()) if "seed" in group else len(group),
        }
        for metric in MAIN_METRICS:
            class_mean, class_std = _mean_std(group, metric)
            hop_mean, hop_std = _mean_std(hopfield, metric)
            att_mean, att_std = _mean_std(attention, metric)
            row[f"class_aware_{metric}_mean_std"] = format_mean_std(class_mean, class_std)
            if metric in ("auc", "f1"):
                row[f"hopfield_{metric}_mean_std"] = format_mean_std(hop_mean, hop_std)
                row[f"attention_{metric}_mean_std"] = format_mean_std(att_mean, att_std)
                row[f"delta_{metric}_vs_attention"] = class_mean - att_mean
            row[f"delta_{metric}_vs_hopfield"] = class_mean - hop_mean
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values("dataset").reset_index(drop=True)


def build_class_aware_evidence_table(records: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    # Source metrics already end in ``_mean``; adding ``_std`` yields the requested
    # public ``*_mean_std`` columns containing the formatted pair.
    columns = ["dataset", "method", "num_class_queries"] + [f"{metric}_std" for metric in INTERPRETABILITY_METRICS]
    if selected.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for item in selected.to_dict("records"):
        group = records[(records["dataset"] == item["dataset"]) & (records["method"] == item["method"])]
        row: dict[str, Any] = {
            "dataset": item["dataset"], "method": item["method"],
            "num_class_queries": group["num_class_queries"].dropna().iloc[0] if "num_class_queries" in group and group["num_class_queries"].notna().any() else np.nan,
        }
        for metric in INTERPRETABILITY_METRICS:
            mean, std = _mean_std(group, metric)
            row[f"{metric}_std"] = format_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values("dataset").reset_index(drop=True)


def build_overall_best_methods_table(records: pd.DataFrame, selected_entropy: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset", "metric", "best_method", "best_mean", "best_std", "second_best_method",
        "second_best_mean", "difference_best_minus_second",
    ]
    if records.empty:
        return pd.DataFrame(columns=columns)
    allowed = {
        "attention_mil_original", "hopfield_pooling_original", "hopfield_pooling_threshold_calibrated",
        "hopfield_pooling_learnable_beta", *BASE_CLASS_AWARE_METHODS,
    }
    allowed.update(
        method for method in records["method"].dropna().astype(str).unique()
        if method.startswith("hopfield_pooling_class_aware") and method.endswith("_threshold_calibrated")
    )
    non_entropy = records[records["method"].isin(allowed)]
    candidates = pd.concat([non_entropy, selected_entropy], ignore_index=True)
    rows = []
    for dataset, dataset_group in candidates.groupby("dataset"):
        for metric in RANKING_METRICS:
            if metric not in dataset_group:
                continue
            ranking = dataset_group.groupby("method")[metric].agg(["mean", "std", "count"]).reset_index()
            ranking = ranking.dropna(subset=["mean"]).sort_values(["mean", "method"], ascending=[False, True])
            if ranking.empty:
                continue
            best = ranking.iloc[0]
            second = ranking.iloc[1] if len(ranking) > 1 else None
            rows.append({
                "dataset": dataset, "metric": metric, "best_method": best["method"],
                "best_mean": best["mean"], "best_std": best["std"],
                "second_best_method": second["method"] if second is not None else "",
                "second_best_mean": second["mean"] if second is not None else np.nan,
                "difference_best_minus_second": best["mean"] - second["mean"] if second is not None else np.nan,
            })
    return pd.DataFrame(rows, columns=columns).sort_values(["dataset", "metric"]).reset_index(drop=True)


def build_main_paired_comparisons_table(
    records: pd.DataFrame, selected_entropy: pd.DataFrame, selected_class_aware: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "comparison", "dataset_scope", "metric", "n_pairs", "mean_method_a", "mean_method_b",
        "mean_difference", "p_value", "status",
    ]
    if records.empty:
        return pd.DataFrame(columns=columns)
    metrics = [metric for metric in ["auc", "f1", "balanced_accuracy", "accuracy", "average_precision"] if metric in records]
    comparisons = [
        ("hopfield_pooling_original", "attention_mil_original"),
        ("hopfield_pooling_threshold_calibrated", "hopfield_pooling_original"),
        ("hopfield_pooling_learnable_beta", "hopfield_pooling_original"),
        ("hopfield_pooling_entropy_regularized", "hopfield_pooling_original"),
    ]
    method_sources: dict[str, pd.DataFrame] = {"hopfield_pooling_entropy_regularized": selected_entropy}
    best_records = _records_for_best_class_aware(records, selected_class_aware)
    if not best_records.empty:
        best_records = best_records.copy()
        best_records["method"] = "best_class_aware_by_dataset"
        comparisons.append(("best_class_aware_by_dataset", "hopfield_pooling_original"))
        method_sources["best_class_aware_by_dataset"] = best_records
    if (records["method"] == "hopfield_pooling_class_aware_k2").any():
        comparisons.append(("hopfield_pooling_class_aware_k2", "attention_mil_original"))
    tests = paired_wilcoxon_for_comparisons(records, comparisons, metrics, method_sources)
    if tests.empty:
        return pd.DataFrame(columns=columns)
    tests = tests[tests["n_pairs"] > 0].copy()
    return tests[columns].reset_index(drop=True)


def save_table_and_latex(
    table: pd.DataFrame,
    stem: str,
    tables_dir: Path,
    latex_dir: Path,
    macro_section: str,
    manifest: list[dict[str, str]],
) -> None:
    csv_path = tables_dir / f"{stem}.csv"
    tex_path = latex_dir / f"{stem}.tex"
    table.to_csv(csv_path, index=False, float_format="%.4f")
    latex = table.to_latex(index=False, escape=False, float_format=lambda value: f"{value:.4f}")
    tex_path.write_text(latex, encoding="utf-8")
    description = TABLE_DESCRIPTIONS[stem]
    manifest.extend([
        {"artifact_type": "table", "macro_section": macro_section, "filename": csv_path.name,
         "path": str(csv_path), "description": description},
        {"artifact_type": "latex_table", "macro_section": macro_section, "filename": tex_path.name,
         "path": str(tex_path), "description": description},
    ])


def _record_figure(path: Path, macro_section: str, description: str, manifest: list[dict[str, str]]) -> None:
    manifest.append({"artifact_type": "figure", "macro_section": macro_section, "filename": path.name,
                     "path": str(path), "description": description})


def plot_grouped_bars(
    summary: pd.DataFrame,
    path: Path,
    ylabel: str,
    dpi: int,
    method_order: Iterable[str] | None = None,
) -> bool:
    if summary.empty:
        return False
    datasets = sorted(summary["dataset"].dropna().unique())
    methods = list(method_order or sorted(summary["method"].dropna().unique()))
    methods = [method for method in methods if (summary["method"] == method).any()]
    if not datasets or not methods:
        return False
    x = np.arange(len(datasets))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.45 * len(datasets)), 4.8))
    for index, method in enumerate(methods):
        part = summary[summary["method"] == method].set_index("dataset").reindex(datasets)
        ax.bar(x - 0.4 + width / 2 + index * width, part["mean"], width,
               yerr=part["std"].fillna(0), capsize=3, label=METHOD_LABELS.get(method, method))
    ax.set_xticks(x, datasets)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return True


def plot_delta_bars(table: pd.DataFrame, path: Path, dpi: int) -> bool:
    if table.empty or "delta_f1_mean" not in table:
        return False
    plot = table.dropna(subset=["delta_f1_mean"])
    if plot.empty:
        return False
    labels = {
        "threshold_calibrated": "Threshold calibration",
        "learnable_beta": "Learnable beta",
        "entropy_regularized": "Entropy regularization",
    }
    datasets = sorted(plot["dataset"].unique())
    improvements = [value for value in labels if (plot["improvement"] == value).any()]
    x = np.arange(len(datasets)); width = 0.8 / max(len(improvements), 1)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(datasets)), 4.8))
    for index, improvement in enumerate(improvements):
        part = plot[plot["improvement"] == improvement].set_index("dataset").reindex(datasets)
        ax.bar(x - 0.4 + width / 2 + index * width, part["delta_f1_mean"], width, label=labels[improvement])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, datasets); ax.set_ylabel("Paired ΔF1 vs. HopfieldPooling")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    fig.savefig(path, dpi=dpi); plt.close(fig)
    return True


def plot_learned_beta(records: pd.DataFrame, path: Path, dpi: int) -> bool:
    subset = records[records["method"] == "hopfield_pooling_learnable_beta"] if not records.empty else pd.DataFrame()
    if subset.empty or "beta_final" not in subset or subset["beta_final"].notna().sum() == 0:
        return False
    summary = subset.groupby("dataset")["beta_final"].agg(["mean", "std"]).reset_index().sort_values("dataset")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(summary["dataset"], summary["mean"], yerr=summary["std"].fillna(0), fmt="o", capsize=4)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Initial β = 1.0")
    ax.set_ylabel("Learned β"); ax.legend(frameon=False); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    fig.savefig(path, dpi=dpi); plt.close(fig)
    return True


def plot_class_aware_query_effect(records: pd.DataFrame, metric: str, path: Path, dpi: int) -> bool:
    subset = records[records["method"].isin(QUERY_SWEEP_METHODS)] if not records.empty else pd.DataFrame()
    if subset.empty or metric not in subset:
        return False
    if "num_class_queries" not in subset or subset["num_class_queries"].isna().all():
        query_map = {method: int(method.rsplit("k", 1)[1]) for method in QUERY_SWEEP_METHODS}
        subset = subset.copy(); subset["num_class_queries"] = subset["method"].map(query_map)
    summary = subset.groupby(["dataset", "num_class_queries"])[metric].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for dataset, group in summary.groupby("dataset"):
        group = group.sort_values("num_class_queries")
        ax.errorbar(group["num_class_queries"], group["mean"], yerr=group["std"].fillna(0),
                    marker="o", capsize=3, label=dataset)
    ax.set_xticks([1, 2, 4]); ax.set_xlabel("Queries per class (K)"); ax.set_ylabel(metric.upper())
    ax.legend(frameon=False, ncol=2); ax.grid(alpha=0.2); fig.tight_layout()
    fig.savefig(path, dpi=dpi); plt.close(fig)
    return True


def _plot_best_evidence(records: pd.DataFrame, selected: pd.DataFrame, path: Path, dpi: int) -> bool:
    best = _records_for_best_class_aware(records, selected)
    required = ["evidence_gap_pos_bags_mean", "evidence_gap_neg_bags_mean"]
    if best.empty or not all(column in best for column in required):
        return False
    summary = best.groupby("dataset")[required].mean().sort_index()
    x = np.arange(len(summary)); width = 0.36
    fig, ax = plt.subplots(figsize=(max(7.5, 1.45 * len(summary)), 4.8))
    ax.bar(x - width / 2, summary[required[0]], width, label="Positive bags")
    ax.bar(x + width / 2, summary[required[1]], width, label="Negative bags")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, summary.index); ax.set_ylabel("Evidence gap")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    fig.savefig(path, dpi=dpi); plt.close(fig)
    return True


def _plot_best_overlap(records: pd.DataFrame, selected: pd.DataFrame, path: Path, dpi: int) -> bool:
    best = _records_for_best_class_aware(records, selected)
    metric = "pos_neg_attention_overlap_mean"
    if best.empty or metric not in best or best[metric].notna().sum() == 0:
        return False
    summary = best.groupby("dataset")[metric].agg(["mean", "std"]).sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(summary.index, summary["mean"], yerr=summary["std"].fillna(0), capsize=4)
    ax.set_ylabel("Positive–negative attention overlap")
    ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=0.2); fig.tight_layout()
    fig.savefig(path, dpi=dpi); plt.close(fig)
    return True


def write_manifest(output_dir: Path, manifest: list[dict[str, str]]) -> Path:
    path = output_dir / "final_results_manifest.csv"
    frame = pd.DataFrame(manifest, columns=["artifact_type", "macro_section", "filename", "path", "description"])
    frame.to_csv(path, index=False)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the essential final MIL result artifacts.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--artigo2-results-dir", type=Path, default=Path("results"))
    parser.add_argument("--artigo3-results-dir", type=Path, default=Path("results_artigo3"))
    parser.add_argument("--artigo2-analysis-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("final_results"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--force", action="store_true", help="Allow replacement of existing files in the output directory.")
    return parser.parse_args()


def _validate_output(output_dir: Path, protected: list[Path], force: bool) -> None:
    if output_dir in protected:
        raise ValueError(f"Output directory cannot be a source directory: {output_dir}")
    existing = [path for path in output_dir.rglob("*") if path.is_file()] if output_dir.exists() else []
    if existing and not force:
        raise FileExistsError(
            f"Output directory already contains {len(existing)} file(s): {output_dir}. Use --force to replace generated artifacts."
        )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")
    root = args.project_root.resolve()
    artigo2_results = _resolve_under(root, args.artigo2_results_dir)
    artigo3_results = _resolve_under(root, args.artigo3_results_dir)
    artigo2_analysis = _resolve_under(root, args.artigo2_analysis_dir)
    output = _resolve_under(root, args.output_dir)
    _validate_output(output, [artigo2_results, artigo3_results, artigo2_analysis], args.force)
    tables_dir, latex_dir, figures_dir = ensure_output_dirs(output)
    manifest: list[dict[str, str]] = []

    best_preliminary, hopfield_hparams = load_artigo2_best_results(artigo2_analysis)
    records = load_artigo3_records(artigo3_results)
    selected_entropy, entropy_choices = select_best_entropy_by_validation(records) if not records.empty else (pd.DataFrame(), pd.DataFrame())
    if records.empty or not (records.get("method", pd.Series(dtype=str)) == "hopfield_pooling_entropy_regularized").any():
        LOGGER.warning("No entropy-regularization results; entropy rows and comparisons will be omitted")
    selected_class = select_best_class_aware_by_dataset(records)
    if selected_class.empty:
        LOGGER.warning("No base class-aware results; class-aware tables and figures will be omitted")

    selected_baselines = build_selected_baseline_table(best_preliminary, hopfield_hparams, artigo2_results)
    baseline_repeated = build_baseline_repeated_table(selected_baselines, records)
    incremental = build_incremental_improvements_table(records, selected_entropy, entropy_choices)
    overall = build_overall_best_methods_table(records, selected_entropy)
    paired = build_main_paired_comparisons_table(records, selected_entropy, selected_class)

    save_table_and_latex(selected_baselines, "01_selected_baseline_configurations", tables_dir, latex_dir,
                         "Baseline Selection", manifest)
    save_table_and_latex(baseline_repeated, "02_baseline_selection_and_repeated_evaluation", tables_dir, latex_dir,
                         "Baseline Selection", manifest)
    save_table_and_latex(incremental, "03_incremental_improvements_summary", tables_dir, latex_dir,
                         "Incremental Improvements", manifest)
    if not selected_class.empty:
        class_comparison = build_best_class_aware_table(records, selected_class)
        class_evidence = build_class_aware_evidence_table(records, selected_class)
        save_table_and_latex(class_comparison, "04_best_class_aware_vs_baselines", tables_dir, latex_dir,
                             "Performance of Class-Aware HopfieldPooling", manifest)
        save_table_and_latex(class_evidence, "05_class_aware_evidence_behavior", tables_dir, latex_dir,
                             "Performance of Class-Aware HopfieldPooling", manifest)
    save_table_and_latex(overall, "06_overall_best_methods_by_dataset", tables_dir, latex_dir,
                         "Performance of Class-Aware HopfieldPooling", manifest)
    save_table_and_latex(paired, "07_main_paired_comparisons", tables_dir, latex_dir,
                         "Performance of Class-Aware HopfieldPooling", manifest)

    baseline_summary = records[records["method"].isin(BASELINES)].groupby(["dataset", "method"]).agg(
        mean=("auc", "mean"), std=("auc", "std")
    ).reset_index() if not records.empty and "auc" in records else pd.DataFrame()
    path = figures_dir / "01_baseline_repeated_auc.png"
    if plot_grouped_bars(baseline_summary, path, "AUC", args.dpi, BASELINES):
        _record_figure(path, "Baseline Selection", "Repeated baseline AUC (mean ± standard deviation).", manifest)
    baseline_f1 = records[records["method"].isin(BASELINES)].groupby(["dataset", "method"]).agg(
        mean=("f1", "mean"), std=("f1", "std")
    ).reset_index() if not records.empty and "f1" in records else pd.DataFrame()
    path = figures_dir / "02_baseline_repeated_f1.png"
    if plot_grouped_bars(baseline_f1, path, "F1", args.dpi, BASELINES):
        _record_figure(path, "Baseline Selection", "Repeated baseline F1 (mean ± standard deviation).", manifest)

    path = figures_dir / "03_incremental_improvements_delta_f1.png"
    if plot_delta_bars(incremental, path, args.dpi):
        _record_figure(path, "Incremental Improvements", "Paired F1 changes from the three incremental improvements.", manifest)
    path = figures_dir / "04_learned_beta_by_dataset.png"
    if plot_learned_beta(records, path, args.dpi):
        _record_figure(path, "Incremental Improvements", "Final learned beta by dataset.", manifest)

    if not selected_class.empty:
        for metric, filename in [("auc", "05_class_aware_auc_by_k.png"), ("f1", "06_class_aware_f1_by_k.png")]:
            path = figures_dir / filename
            if plot_class_aware_query_effect(records, metric, path, args.dpi):
                _record_figure(path, "Performance of Class-Aware HopfieldPooling",
                               f"Effect of class-query count K on {metric.upper()}.", manifest)
        best_records = _records_for_best_class_aware(records, selected_class).copy()
        best_records["method"] = "best_class_aware"
        comparison_records = pd.concat([records[records["method"].isin(BASELINES)], best_records], ignore_index=True)
        comparison_summary = comparison_records.groupby(["dataset", "method"])["auc"].agg(["mean", "std"]).reset_index()
        path = figures_dir / "07_best_class_aware_vs_baselines_auc.png"
        if plot_grouped_bars(comparison_summary, path, "AUC", args.dpi, [*BASELINES, "best_class_aware"]):
            _record_figure(path, "Performance of Class-Aware HopfieldPooling",
                           "Best class-aware AUC compared with the original baselines.", manifest)
        path = figures_dir / "08_class_aware_evidence_gap.png"
        if _plot_best_evidence(records, selected_class, path, args.dpi):
            _record_figure(path, "Performance of Class-Aware HopfieldPooling",
                           "Positive- and negative-bag evidence gaps for the best class-aware variants.", manifest)
        path = figures_dir / "09_class_aware_attention_overlap.png"
        if _plot_best_overlap(records, selected_class, path, args.dpi):
            _record_figure(path, "Performance of Class-Aware HopfieldPooling",
                           "Positive/negative attention overlap for the best class-aware variants.", manifest)

    manifest_path = write_manifest(output, manifest)
    LOGGER.info("Generated %d artifacts plus manifest in %s", len(manifest), output)
    LOGGER.info("Tables: %d | LaTeX tables: %d | Figures: %d",
                sum(item["artifact_type"] == "table" for item in manifest),
                sum(item["artifact_type"] == "latex_table" for item in manifest),
                sum(item["artifact_type"] == "figure" for item in manifest))
    LOGGER.info("Manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
