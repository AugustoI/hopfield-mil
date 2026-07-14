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

from config import DATASETS, FIGURES_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, TABLES_DIR
from logging_utils import setup_logger
from utils import ensure_dir, load_json


def load_experiment_records(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(results_dir.glob("*/*/*/final_metrics.json")):
        config_path = metrics_path.with_name("config.json")
        metrics = load_json(metrics_path)
        config = load_json(config_path) if config_path.exists() else {}
        rows.append(
            {
                **config,
                **metrics,
                "metrics_path": str(metrics_path),
                "experiment_dir": str(metrics_path.parent),
            }
        )
    return pd.DataFrame(rows)


def dataset_characterization(processed_root: Path, tables_dir: Path) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        metadata_path = processed_root / dataset / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = load_json(metadata_path)
        rows.append(
            {
                "dataset": dataset,
                "domain": metadata.get("domain"),
                "num_bags": metadata.get("num_bags"),
                "num_instances": metadata.get("num_instances"),
                "num_features": metadata.get("num_features"),
                "instances_per_bag_mean": metadata.get("instances_per_bag_mean"),
                "instances_per_bag_median": metadata.get("instances_per_bag_median"),
                "instances_per_bag_min": metadata.get("instances_per_bag_min"),
                "instances_per_bag_max": metadata.get("instances_per_bag_max"),
                "positive_ratio": metadata.get("positive_ratio"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "dataset_characterization.csv", index=False)
    return df


def select_best_by_validation(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    selected = []
    for _, group in df.groupby(["dataset", "method"], dropna=False):
        if "val_auc" in group.columns and group["val_auc"].notna().any():
            idx = group["val_auc"].astype(float).idxmax()
        elif "val_loss" in group.columns and group["val_loss"].notna().any():
            idx = group["val_loss"].astype(float).idxmin()
        else:
            idx = group.index[0]
        selected.append(df.loc[idx])
    return pd.DataFrame(selected).reset_index(drop=True)


def save_best_results(best: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    columns = [
        "dataset",
        "method",
        "config_id",
        "seed",
        "auc",
        "f1",
        "accuracy",
        "error",
        "precision",
        "recall",
        "balanced_accuracy",
        "train_time_sec",
        "num_parameters",
    ]
    available = [col for col in columns if col in best.columns]
    out = best[available].copy() if available else pd.DataFrame()
    out = out.rename(
        columns={
            "config_id": "best_config",
            "method": "method",
            "train_time_sec": "tempo_de_treino",
            "num_parameters": "numero_de_parametros",
        }
    )
    out.to_csv(tables_dir / "best_results_by_dataset_method.csv", index=False)
    return out


def save_comparison(best: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    rows = []
    for dataset, group in best.groupby("dataset"):
        hop = group[group["method"] == "hopfield_pooling"]
        att = group[group["method"] == "attention_mil"]
        if hop.empty or att.empty:
            continue
        hop = hop.iloc[0]
        att = att.iloc[0]
        rows.append(
            {
                "dataset": dataset,
                "auc_hopfield": hop.get("auc"),
                "auc_attention": att.get("auc"),
                "auc_difference_hopfield_minus_attention": diff(hop.get("auc"), att.get("auc")),
                "f1_hopfield": hop.get("f1"),
                "f1_attention": att.get("f1"),
                "f1_difference": diff(hop.get("f1"), att.get("f1")),
                "accuracy_hopfield": hop.get("accuracy"),
                "accuracy_attention": att.get("accuracy"),
                "accuracy_difference": diff(hop.get("accuracy"), att.get("accuracy")),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "comparison_hopfield_vs_attention.csv", index=False)
    return out


def save_hopfield_best_hyperparameters(best: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    hop = best[best.get("method", pd.Series(dtype=str)) == "hopfield_pooling"].copy()
    columns = [
        "dataset",
        "hidden_dim",
        "num_heads",
        "update_steps",
        "scaling",
        "dropout",
        "learning_rate",
        "auc",
        "f1",
        "attention_entropy_mean",
        "max_attention_mean",
        "k90_mean",
        "k90_ratio_mean",
    ]
    out = hop[[col for col in columns if col in hop.columns]] if not hop.empty else pd.DataFrame(columns=columns)
    out.to_csv(tables_dir / "hopfield_best_hyperparameters.csv", index=False)
    return out


def diff(a: Any, b: Any) -> float | None:
    try:
        if pd.isna(a) or pd.isna(b):
            return None
        return float(a) - float(b)
    except Exception:
        return None


def method_label(method: str) -> str:
    return {
        "hopfield_pooling": "HopfieldPooling",
        "attention_mil": "AttentionMIL",
        "mean_pooling": "MeanPooling",
    }.get(method, method)


def plot_validation_curves(best: pd.DataFrame, figures_dir: Path, logger) -> None:
    for dataset, group in best.groupby("dataset"):
        for metric, ylabel, filename in [
            ("val_auc", "Validation AUC", f"{dataset}_validation_auc_curves.png"),
            ("val_loss", "Validation loss", f"{dataset}_validation_loss_curves.png"),
        ]:
            plt.figure(figsize=(7, 4))
            plotted = False
            for _, row in group.iterrows():
                history_path = Path(row["experiment_dir"]) / "history.csv"
                if not history_path.exists():
                    continue
                history = pd.read_csv(history_path)
                if metric not in history.columns:
                    continue
                plt.plot(history["epoch"], history[metric], label=method_label(row["method"]))
                plotted = True
            if plotted:
                plt.xlabel("Epoch")
                plt.ylabel(ylabel)
                plt.title(f"{dataset}: {ylabel}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(figures_dir / filename, dpi=200)
            else:
                logger.warning("No validation curve data for %s %s", dataset, metric)
            plt.close()


def plot_attention_distributions(best: pd.DataFrame, figures_dir: Path, logger) -> None:
    for dataset, group in best.groupby("dataset"):
        for column, xlabel, filename in [
            ("k90_ratio", "k90 / bag size", f"{dataset}_k90_distribution.png"),
            ("max_attention", "Maximum attention weight", f"{dataset}_max_attention_distribution.png"),
        ]:
            plt.figure(figsize=(7, 4))
            plotted = False
            for _, row in group.iterrows():
                bag_path = Path(row["experiment_dir"]) / "bag_level_results.csv"
                if not bag_path.exists():
                    continue
                bag_df = pd.read_csv(bag_path)
                if column not in bag_df.columns or not bag_df[column].notna().any():
                    logger.warning("No %s data for %s/%s", column, dataset, row["method"])
                    continue
                plt.hist(bag_df[column].dropna(), bins=20, alpha=0.5, label=method_label(row["method"]))
                plotted = True
            if plotted:
                plt.xlabel(xlabel)
                plt.ylabel("Bags")
                plt.title(f"{dataset}: {xlabel}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(figures_dir / filename, dpi=200)
            plt.close()


def grouped_bar(best: pd.DataFrame, metric: str, path: Path, ylabel: str) -> None:
    if best.empty or metric not in best.columns:
        return
    pivot = best.pivot_table(index="dataset", columns="method", values=metric, aggfunc="first")
    datasets = list(pivot.index)
    methods = list(pivot.columns)
    x = np.arange(len(datasets))
    width = 0.8 / max(len(methods), 1)
    plt.figure(figsize=(8, 4))
    for i, method in enumerate(methods):
        plt.bar(x + i * width - 0.4 + width / 2, pivot[method], width=width, label=method_label(method))
    plt.xticks(x, datasets, rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_global_figures(best: pd.DataFrame, comparison: pd.DataFrame, all_results: pd.DataFrame, figures_dir: Path) -> None:
    grouped_bar(best, "auc", figures_dir / "global_auc_by_dataset_method.png", "AUC")
    grouped_bar(best, "f1", figures_dir / "global_f1_by_dataset_method.png", "F1")

    if not comparison.empty:
        plt.figure(figsize=(7, 4))
        plt.bar(comparison["dataset"], comparison["auc_difference_hopfield_minus_attention"])
        plt.axhline(0.0, color="black", linewidth=1)
        plt.ylabel("AUC difference")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(figures_dir / "global_auc_difference_hopfield_minus_attention.png", dpi=200)
        plt.close()

    hop = all_results[all_results.get("method", pd.Series(dtype=str)) == "hopfield_pooling"].copy()
    if not hop.empty and "scaling" in hop.columns:
        scaling = hop.groupby("scaling", dropna=True)["auc"].mean().reset_index()
        plt.figure(figsize=(6, 4))
        plt.plot(scaling["scaling"], scaling["auc"], marker="o")
        plt.xlabel("Scaling / beta")
        plt.ylabel("Mean test AUC")
        plt.tight_layout()
        plt.savefig(figures_dir / "hopfield_scaling_ablation_auc.png", dpi=200)
        plt.close()

    if not hop.empty and "update_steps" in hop.columns:
        steps = hop.groupby("update_steps", dropna=True)["auc"].mean().reset_index()
        plt.figure(figsize=(6, 4))
        plt.bar(steps["update_steps"].astype(str), steps["auc"])
        plt.xlabel("Update steps")
        plt.ylabel("Mean test AUC")
        plt.tight_layout()
        plt.savefig(figures_dir / "hopfield_update_steps_ablation_auc.png", dpi=200)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze saved MIL experiment results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.figures_dir)
    ensure_dir(args.tables_dir)
    logger = setup_logger("analyze_results")

    dataset_characterization(args.processed_root, args.tables_dir)
    all_results = load_experiment_records(args.results_dir)
    if all_results.empty:
        logger.warning("No experiment results found in %s", args.results_dir)
        return

    best = select_best_by_validation(all_results)
    save_best_results(best, args.tables_dir)
    comparison = save_comparison(best, args.tables_dir)
    save_hopfield_best_hyperparameters(best, args.tables_dir)
    plot_validation_curves(best, args.figures_dir, logger)
    plot_attention_distributions(best, args.figures_dir, logger)
    plot_global_figures(best, comparison, all_results, args.figures_dir)
    logger.info("Analysis outputs written to %s and %s", args.tables_dir, args.figures_dir)


if __name__ == "__main__":
    main()
