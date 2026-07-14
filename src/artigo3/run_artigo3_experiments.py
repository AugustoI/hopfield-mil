from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from config import DATASETS, PROCESSED_DATA_DIR, PROJECT_ROOT
from class_aware_analysis import aggregate_class_aware_metrics, class_aware_bag_rows, is_class_aware_method
from entropy_analysis import ENTROPY_MODES, association_entropy, entropy_regularized_loss
from logging_utils import setup_logger
from metrics import (
    aggregate_attention_summaries,
    attention_summary,
    binary_classification_metrics,
    classification_report_frame,
    confusion_matrix_frame,
)
from mil_data import create_dataloaders
from models.attention_mil import AttentionMIL
from models.class_aware_hopfield_pooling_mil import CLASSIFIER_MODES, ClassAwareHopfieldPoolingMIL
from models.hopfield_pooling_mil import HopfieldPoolingMIL
from threshold_calibration import calibrate_threshold
from utils import count_parameters, ensure_dir, load_json, save_json, set_seed


METHODS = [
    "attention_mil_original",
    "attention_mil_threshold_calibrated",
    "hopfield_pooling_original",
    "hopfield_pooling_threshold_calibrated",
    "hopfield_pooling_learnable_beta",
    "hopfield_pooling_entropy_regularized",
]
CLASS_AWARE_METHODS = [
    "hopfield_pooling_class_aware_k1",
    "hopfield_pooling_class_aware_k2",
    "hopfield_pooling_class_aware_k4",
    "hopfield_pooling_class_aware_k2_margin",
    "hopfield_pooling_class_aware_k2_margin_diversity",
    "hopfield_pooling_class_aware_k1_threshold_calibrated",
    "hopfield_pooling_class_aware_k2_threshold_calibrated",
    "hopfield_pooling_class_aware_k4_threshold_calibrated",
    "hopfield_pooling_class_aware_custom",
]
METHOD_CHOICES = METHODS + CLASS_AWARE_METHODS
CLASS_AWARE_PRESETS = {
    "hopfield_pooling_class_aware_k1": (1, False, False, 0.0, 0.0),
    "hopfield_pooling_class_aware_k2": (2, False, False, 0.0, 0.0),
    "hopfield_pooling_class_aware_k4": (4, False, False, 0.0, 0.0),
    "hopfield_pooling_class_aware_k2_margin": (2, True, False, 0.1, 0.0),
    "hopfield_pooling_class_aware_k2_margin_diversity": (2, True, True, 0.1, 0.01),
}
CALIBRATED_CLASS_AWARE_BASE = {
    "hopfield_pooling_class_aware_k1_threshold_calibrated": "hopfield_pooling_class_aware_k1",
    "hopfield_pooling_class_aware_k2_threshold_calibrated": "hopfield_pooling_class_aware_k2",
    "hopfield_pooling_class_aware_k4_threshold_calibrated": "hopfield_pooling_class_aware_k4",
}
DEFAULT_SEEDS = [42, 7, 13, 21, 33, 51, 69, 87, 101, 123]
HPARAM_KEYS = {
    "attention_mil": ["hidden_dim", "dropout", "learning_rate", "weight_decay", "attention_dim", "gated_attention"],
    "hopfield_pooling": [
        "hidden_dim", "dropout", "learning_rate", "weight_decay", "num_heads", "num_queries",
        "update_steps", "scaling", "normalize_patterns",
    ],
}


def split_sha256(processed_root: Path, dataset: str) -> str:
    return hashlib.sha256((processed_root / dataset / "splits.json").read_bytes()).hexdigest()


def load_artigo2_baselines(
    artigo2_results_dir: Path,
    artigo2_summary: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    if artigo2_summary is None:
        artigo2_summary = artigo2_results_dir.parent / "analysis_outputs" / "tables" / "best_results_by_dataset_method.csv"
    if not artigo2_summary.exists():
        raise FileNotFoundError(f"Artigo 2 summary not found: {artigo2_summary}")
    summary = pd.read_csv(artigo2_summary)
    required = {"dataset", "method", "best_config"}
    if not required.issubset(summary.columns):
        raise ValueError(f"Artigo 2 summary must contain {sorted(required)}")
    baselines: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary.itertuples(index=False):
        if row.method not in HPARAM_KEYS:
            continue
        config_path = artigo2_results_dir / row.method / row.dataset / row.best_config / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Source config for Artigo 2 baseline not found: {config_path}")
        source = load_json(config_path)
        hparams = {key: source[key] for key in HPARAM_KEYS[row.method] if key in source}
        hparams.update(
            {
                "artigo2_source_config_id": str(row.best_config),
                "artigo2_source_config_path": str(config_path),
            }
        )
        baselines[(str(row.dataset), str(row.method))] = hparams
    missing = [(dataset, family) for dataset in DATASETS for family in HPARAM_KEYS if (dataset, family) not in baselines]
    if missing:
        raise ValueError(f"Missing Artigo 2 baselines: {missing}")
    return baselines


def stable_run_id(config: dict[str, Any]) -> str:
    ignored = {"results_dir", "logs_dir", "device_resolved"}
    canonical = json.dumps({k: v for k, v in config.items() if k not in ignored}, sort_keys=True, default=str)
    return f"seed{config['seed']}_{hashlib.sha1(canonical.encode()).hexdigest()[:12]}"


def build_model(
    family: str,
    input_dim: int,
    hparams: dict[str, Any],
    learnable_beta: bool = False,
    class_aware_config: dict[str, Any] | None = None,
) -> nn.Module:
    if family == "attention_mil":
        return AttentionMIL(
            input_dim=input_dim,
            hidden_dim=int(hparams["hidden_dim"]),
            attention_dim=int(hparams.get("attention_dim", 64)),
            dropout=float(hparams["dropout"]),
            gated_attention=bool(hparams.get("gated_attention", False)),
        )
    if family == "hopfield_pooling":
        return HopfieldPoolingMIL(
            input_dim=input_dim,
            hidden_dim=int(hparams["hidden_dim"]),
            dropout=float(hparams["dropout"]),
            num_heads=int(hparams.get("num_heads", 1)),
            num_queries=int(hparams.get("num_queries", 1)),
            update_steps=1,
            scaling=1.0,
            normalize_patterns=bool(hparams.get("normalize_patterns", True)),
            learnable_beta=learnable_beta,
            beta_initial=1.0,
        )
    if family == "class_aware_hopfield_pooling":
        if class_aware_config is None:
            raise ValueError("class_aware_config is required for the class-aware model")
        return ClassAwareHopfieldPoolingMIL(
            input_dim=input_dim,
            hidden_dim=int(hparams["hidden_dim"]),
            dropout=float(hparams["dropout"]),
            num_heads=int(hparams.get("num_heads", 1)),
            num_class_queries=int(class_aware_config["num_class_queries"]),
            beta=1.0,
            classifier_mode=str(class_aware_config["classifier_mode"]),
            prototype_pooling="mean",
            use_margin_loss=bool(class_aware_config["use_margin_loss"]),
            use_diversity_loss=bool(class_aware_config["use_diversity_loss"]),
            margin_lambda=float(class_aware_config["margin_lambda"]),
            diversity_lambda=float(class_aware_config["diversity_lambda"]),
            margin_value=float(class_aware_config["margin_value"]),
            normalize_patterns=bool(hparams.get("normalize_patterns", True)),
        )
    raise ValueError(f"Unknown family: {family}")


def forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    device: str,
    return_attention: bool = False,
    return_association: bool = False,
) -> dict[str, Any]:
    output = model(
        batch["bags"].to(device),
        mask=batch["mask"].to(device),
        return_attention=return_attention,
        **({"labels": batch["labels"].to(device)} if isinstance(model, ClassAwareHopfieldPoolingMIL) else {}),
        **({"return_association": return_association} if isinstance(model, HopfieldPoolingMIL) else {}),
    )
    output["labels"] = batch["labels"].to(device)
    return output


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    lambda_entropy: float = 0.0,
    entropy_mode: str = "minimize",
) -> dict[str, Any]:
    model.train()
    y_true: list[int] = []
    y_prob: list[float] = []
    totals = {"bce_loss": 0.0, "objective_loss": 0.0, "entropy": 0.0}
    class_aware = isinstance(model, ClassAwareHopfieldPoolingMIL)
    if class_aware:
        totals.update({"margin_loss": 0.0, "diversity_loss": 0.0})
    total_items = 0
    regularize = lambda_entropy > 0
    for batch in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        output = forward_batch(model, batch, device, return_association=regularize)
        bce = criterion(output["logits"], output["labels"])
        entropy = association_entropy(output["association"]) if regularize else bce.new_zeros(())
        if class_aware:
            margin = output["loss_margin"]
            diversity = output["loss_diversity"]
            margin_weight = model.margin_lambda if model.use_margin_loss else 0.0
            diversity_weight = model.diversity_lambda if model.use_diversity_loss else 0.0
            objective = bce + margin_weight * margin + diversity_weight * diversity
        else:
            margin = diversity = bce.new_zeros(())
            objective = entropy_regularized_loss(bce, entropy, lambda_entropy, entropy_mode) if regularize else bce
        objective.backward()
        optimizer.step()
        labels = output["labels"].detach().cpu().numpy()
        probs = torch.sigmoid(output["logits"]).detach().cpu().numpy()
        n = len(labels)
        total_items += n
        totals["bce_loss"] += float(bce.item()) * n
        totals["objective_loss"] += float(objective.item()) * n
        totals["entropy"] += float(entropy.item()) * n
        if class_aware:
            totals["margin_loss"] += float(margin.item()) * n
            totals["diversity_loss"] += float(diversity.item()) * n
        y_true.extend(labels.astype(int).tolist())
        y_prob.extend(probs.tolist())
    metrics, _, _ = binary_classification_metrics(np.asarray(y_true), np.asarray(y_prob), 0.5)
    for key in totals:
        metrics[key] = totals[key] / max(total_items, 1)
    metrics["loss"] = metrics["bce_loss"]
    if class_aware:
        metrics["loss_bce"] = metrics["bce_loss"]
        metrics["loss_margin"] = metrics["margin_loss"]
        metrics["loss_diversity"] = metrics["diversity_loss"]
        metrics["loss_total"] = metrics["objective_loss"]
    return metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: nn.Module, device: str, return_attention: bool) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_prob: list[float] = []
    bag_ids: list[int] = []
    bag_sizes: list[int] = []
    weights: list[Any] = []
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    evidence_gaps: list[float] = []
    positive_attention_weights: list[Any] = []
    negative_attention_weights: list[Any] = []
    margin_loss_total = 0.0
    diversity_loss_total = 0.0
    total_loss = 0.0
    total_items = 0
    for batch in tqdm(loader, desc="eval", leave=False):
        output = forward_batch(model, batch, device, return_attention=return_attention)
        loss = criterion(output["logits"], output["labels"])
        labels = output["labels"].cpu().numpy()
        probs = torch.sigmoid(output["logits"]).cpu().numpy()
        total_loss += float(loss.item()) * len(labels)
        total_items += len(labels)
        y_true.extend(labels.astype(int).tolist())
        y_prob.extend(probs.tolist())
        bag_ids.extend(int(v) for v in batch["bag_ids"])
        bag_sizes.extend(int(v) for v in batch["bag_sizes"])
        attention = output.get("attention")
        if return_attention and isinstance(attention, torch.Tensor):
            attention = attention.cpu()
            mask = batch["mask"].cpu()
            weights.extend(attention[i, mask[i]].numpy() for i in range(attention.shape[0]))
        elif return_attention:
            weights.extend([None] * len(labels))
        if isinstance(model, ClassAwareHopfieldPoolingMIL):
            positive_scores.extend(output["positive_score"].cpu().numpy().tolist())
            negative_scores.extend(output["negative_score"].cpu().numpy().tolist())
            evidence_gaps.extend(output["evidence_gap"].cpu().numpy().tolist())
            margin_loss_total += float(output["loss_margin"].item()) * len(labels)
            diversity_loss_total += float(output["loss_diversity"].item()) * len(labels)
            if return_attention:
                positive_attention = output["positive_attention"].cpu()
                negative_attention = output["negative_attention"].cpu()
                mask = batch["mask"].cpu()
                for index in range(len(labels)):
                    positive_attention_weights.append(positive_attention[index, :, mask[index]].numpy())
                    negative_attention_weights.append(negative_attention[index, :, mask[index]].numpy())
    result = {
        "bag_ids": np.asarray(bag_ids, dtype=int),
        "bag_sizes": np.asarray(bag_sizes, dtype=int),
        "y_true": np.asarray(y_true, dtype=int),
        "y_prob": np.asarray(y_prob, dtype=float),
        "attention_weights": weights,
        "loss": total_loss / max(total_items, 1),
    }
    if isinstance(model, ClassAwareHopfieldPoolingMIL):
        query_pos, query_neg = model.class_queries()
        cosine_metrics = model.query_cosine_metrics()
        result.update(
            {
                "positive_score": np.asarray(positive_scores, dtype=float),
                "negative_score": np.asarray(negative_scores, dtype=float),
                "evidence_gap": np.asarray(evidence_gaps, dtype=float),
                "positive_attention_weights": positive_attention_weights,
                "negative_attention_weights": negative_attention_weights,
                "query_pos": query_pos.detach().cpu().numpy(),
                "query_neg": query_neg.detach().cpu().numpy(),
                "loss_margin": margin_loss_total / max(total_items, 1),
                "loss_diversity": diversity_loss_total / max(total_items, 1),
                **{
                    key: (float(value.detach().cpu()) if isinstance(value, torch.Tensor) else None)
                    for key, value in cosine_metrics.items()
                },
            }
        )
    return apply_threshold(result, 0.5)


def apply_threshold(result: dict[str, Any], threshold: float) -> dict[str, Any]:
    updated = dict(result)
    metrics, cm, report = binary_classification_metrics(result["y_true"], result["y_prob"], threshold)
    metrics["loss"] = float(result["loss"])
    metrics["threshold_used"] = float(threshold)
    updated.update(
        {
            "metrics": metrics,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": (result["y_prob"] >= threshold).astype(int),
        }
    )
    return updated


def bag_level_frame(result: dict[str, Any]) -> pd.DataFrame:
    weights = result.get("attention_weights") or [None] * len(result["bag_ids"])
    frame = pd.DataFrame(
        [
            {
                "bag_id": int(result["bag_ids"][i]),
                "y_true": int(result["y_true"][i]),
                "y_pred": int(result["y_pred"][i]),
                "y_prob": float(result["y_prob"][i]),
                "bag_size": int(result["bag_sizes"][i]),
                **attention_summary(weights[i] if i < len(weights) else None),
            }
            for i in range(len(result["bag_ids"]))
        ]
    )
    class_rows = class_aware_bag_rows(result)
    if class_rows:
        frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(class_rows)], axis=1)
    return frame


def object_array(values: list[Any]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        array[index] = value
    return array


def save_variant_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    val_result: dict[str, Any],
    test_result: dict[str, Any],
    training_summary: dict[str, Any],
    threshold_search: pd.DataFrame | None = None,
    source_experiment_dir: Path | None = None,
) -> None:
    ensure_dir(output_dir)
    save_json(config, output_dir / "config.json")
    bag_level = bag_level_frame(test_result)
    bag_level.to_csv(output_dir / "bag_level_results.csv", index=False)
    confusion_matrix_frame(test_result["confusion_matrix"]).to_csv(output_dir / "confusion_matrix.csv")
    classification_report_frame(test_result["classification_report"]).to_csv(
        output_dir / "classification_report.csv", index=False
    )
    np.savez(
        output_dir / "validation_predictions.npz",
        bag_ids=val_result["bag_ids"], y_true=val_result["y_true"], y_prob=val_result["y_prob"],
        y_pred=val_result["y_pred"],
    )
    np.savez(
        output_dir / "test_predictions.npz",
        bag_ids=test_result["bag_ids"], y_true=test_result["y_true"], y_prob=test_result["y_prob"],
        y_pred=test_result["y_pred"],
    )
    np.savez(
        output_dir / "attention_weights.npz",
        bag_ids=test_result["bag_ids"],
        attention_weights=object_array(test_result.get("attention_weights", [])),
    )
    if "positive_score" in test_result:
        np.savez(
            output_dir / "class_aware_attention_weights.npz",
            bag_ids=test_result["bag_ids"],
            positive_attention_weights=object_array(test_result.get("positive_attention_weights", [])),
            negative_attention_weights=object_array(test_result.get("negative_attention_weights", [])),
        )
        np.savez(
            output_dir / "class_queries.npz",
            query_pos=test_result["query_pos"],
            query_neg=test_result["query_neg"],
        )
    if threshold_search is not None:
        threshold_search.to_csv(output_dir / "threshold_search.csv", index=False)
    if source_experiment_dir is not None:
        save_json({"source_experiment_dir": str(source_experiment_dir)}, output_dir / "source_experiment.json")
    class_rows = class_aware_bag_rows(test_result)
    final_metrics = {
        "dataset": config["dataset"], "method": config["method"], "model_family": config["model_family"],
        "run_id": config["run_id"], "seed": config["seed"],
        **training_summary,
        **{f"val_evaluated_{key}": value for key, value in val_result["metrics"].items()},
        **test_result["metrics"],
        **aggregate_attention_summaries(bag_level.to_dict("records")),
        **aggregate_class_aware_metrics(test_result, class_rows),
    }
    save_json(final_metrics, output_dir / "final_metrics.json")


def train_model(
    config: dict[str, Any],
    output_dir: Path,
    processed_root: Path,
    device: str,
    batch_size: int,
    num_workers: int,
    epochs: int,
    patience: int,
    logger: logging.Logger,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    set_seed(int(config["seed"]))
    bundle = create_dataloaders(
        config["dataset"], batch_size, int(config["seed"]), num_workers=num_workers, processed_root=processed_root
    )
    model = build_model(
        config["model_family"], bundle.input_dim, config["hparams"], bool(config.get("learnable_beta", False)),
        class_aware_config=config if config["model_family"] == "class_aware_hopfield_pooling" else None,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["hparams"]["learning_rate"]),
        weight_decay=float(config["hparams"].get("weight_decay", 0.0)),
    )
    best_score = -float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    patience_counter = 0
    history: list[dict[str, Any]] = []
    start = time.time()
    ensure_dir(output_dir)
    save_json(config, output_dir / "config.json")
    beta_initial = float(model.current_beta().detach().cpu()) if isinstance(model, HopfieldPoolingMIL) else None
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_metrics = train_epoch(
            model, bundle.loaders["train"], optimizer, criterion, device,
            float(config.get("lambda_entropy", 0.0)), str(config.get("entropy_mode", "minimize")),
        )
        val_result = evaluate(model, bundle.loaders["val"], criterion, device, return_attention=False)
        score = val_result["metrics"].get("auc")
        score = -val_result["metrics"]["loss"] if score is None else float(score)
        beta = float(model.current_beta().detach().cpu()) if isinstance(model, HopfieldPoolingMIL) else None
        row = {
            "epoch": epoch, "elapsed_sec": time.time() - epoch_start, "selection_score": score, "beta": beta,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_result["metrics"].items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        checkpoint = {
            "model_state_dict": model.state_dict(), "config": config, "epoch": epoch,
            "feature_mean": bundle.feature_mean, "feature_std": bundle.feature_std,
        }
        torch.save(checkpoint, output_dir / "model_last.pt")
        if score > best_score:
            best_score, best_epoch, best_val_metrics, patience_counter = score, epoch, val_result["metrics"].copy(), 0
            torch.save(checkpoint, output_dir / "model_best.pt")
        else:
            patience_counter += 1
        logger.info(
            "%s epoch=%d train_loss=%.4f val_loss=%.4f val_auc=%s beta=%s patience=%d/%d",
            config["run_id"], epoch, train_metrics["loss"], val_result["metrics"]["loss"],
            val_result["metrics"].get("auc"), beta, patience_counter, patience,
        )
        if patience_counter >= patience:
            break
    beta_last = float(model.current_beta().detach().cpu()) if isinstance(model, HopfieldPoolingMIL) else None
    checkpoint = torch.load(output_dir / "model_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    beta_final = float(model.current_beta().detach().cpu()) if isinstance(model, HopfieldPoolingMIL) else None
    val_result = evaluate(model, bundle.loaders["val"], criterion, device, return_attention=False)
    test_result = evaluate(model, bundle.loaders["test"], criterion, device, return_attention=True)
    summary = {
        "best_epoch": best_epoch, "selection_metric": "val_auc", "selection_score": best_score,
        "train_time_sec": time.time() - start, "num_parameters": count_parameters(model),
        "beta_initial": beta_initial, "beta_final": beta_final, "beta_last_epoch": beta_last,
        "lambda_entropy": float(config.get("lambda_entropy", 0.0)),
        "entropy_mode": config.get("entropy_mode"),
        **{f"val_{key}": value for key, value in best_val_metrics.items()},
    }
    if isinstance(model, ClassAwareHopfieldPoolingMIL):
        summary.update(
            {
                "num_class_queries": model.num_class_queries,
                "classifier_mode": model.classifier_mode,
                "prototype_pooling": model.prototype_pooling,
                "use_margin_loss": model.use_margin_loss,
                "use_diversity_loss": model.use_diversity_loss,
                "margin_lambda": model.margin_lambda,
                "diversity_lambda": model.diversity_lambda,
                "margin_value": model.margin_value,
                "beta": model.beta,
            }
        )
    return val_result, test_result, summary


def config_for(
    dataset: str, seed: int, method: str, family: str, hparams: dict[str, Any], args: argparse.Namespace,
    lambda_entropy: float = 0.0, entropy_mode: str | None = None,
) -> dict[str, Any]:
    config = {
        "dataset": dataset, "seed": seed, "method": method, "model_family": family,
        "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "hparams": hparams, "split_policy": "fixed_artigo2", "split_sha256": split_sha256(args.processed_root, dataset),
        "learnable_beta": method == "hopfield_pooling_learnable_beta",
        "lambda_entropy": float(lambda_entropy), "entropy_mode": entropy_mode,
    }
    config["run_id"] = stable_run_id(config)
    return config


def class_aware_config_for(
    dataset: str,
    seed: int,
    method: str,
    hparams: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    preset_method = CALIBRATED_CLASS_AWARE_BASE.get(method, method)
    if preset_method == "hopfield_pooling_class_aware_custom":
        num_queries = int(args.class_aware_num_queries)
        use_margin = bool(args.class_aware_use_margin_loss)
        use_diversity = bool(args.class_aware_use_diversity_loss)
        margin_lambda = float(args.class_aware_margin_lambda)
        diversity_lambda = float(args.class_aware_diversity_lambda)
        classifier_mode = str(args.class_aware_classifier_mode)
    else:
        num_queries, use_margin, use_diversity, margin_lambda, diversity_lambda = CLASS_AWARE_PRESETS[preset_method]
        classifier_mode = "evidence_difference"
    config = {
        "dataset": dataset,
        "seed": seed,
        "method": method,
        "model_family": "class_aware_hopfield_pooling",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "hparams": hparams,
        "split_policy": "fixed_artigo2",
        "split_sha256": split_sha256(args.processed_root, dataset),
        "num_class_queries": num_queries,
        "classifier_mode": classifier_mode,
        "prototype_pooling": "mean",
        "use_margin_loss": use_margin,
        "use_diversity_loss": use_diversity,
        "margin_lambda": margin_lambda,
        "diversity_lambda": diversity_lambda,
        "margin_value": float(args.class_aware_margin_value) if preset_method == "hopfield_pooling_class_aware_custom" else 1.0,
        "beta": 1.0,
    }
    config["run_id"] = stable_run_id(config)
    return config


def output_for(results_dir: Path, config: dict[str, Any]) -> Path:
    return results_dir / config["method"] / config["dataset"] / config["run_id"]


def is_complete(path: Path) -> bool:
    return (path / "final_metrics.json").exists()


def prepare_output(path: Path, resume: bool) -> bool:
    if is_complete(path) and resume:
        return False
    if path.exists():
        raise FileExistsError(f"Experiment directory exists and will not be overwritten: {path}")
    return True


def load_saved_evaluations(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    metrics = load_json(path / "final_metrics.json")
    val_npz = np.load(path / "validation_predictions.npz")
    test_npz = np.load(path / "test_predictions.npz")
    bag_level = pd.read_csv(path / "bag_level_results.csv")
    weights_npz = np.load(path / "attention_weights.npz", allow_pickle=True)
    val_base = {
        "bag_ids": val_npz["bag_ids"], "bag_sizes": np.ones(len(val_npz["bag_ids"]), dtype=int),
        "y_true": val_npz["y_true"], "y_prob": val_npz["y_prob"], "attention_weights": [],
        "loss": float(metrics.get("val_evaluated_loss", metrics.get("val_loss", np.nan))),
    }
    test_base = {
        "bag_ids": test_npz["bag_ids"], "bag_sizes": bag_level["bag_size"].to_numpy(dtype=int),
        "y_true": test_npz["y_true"], "y_prob": test_npz["y_prob"],
        "attention_weights": list(weights_npz["attention_weights"]), "loss": float(metrics["loss"]),
    }
    class_attention_path = path / "class_aware_attention_weights.npz"
    class_queries_path = path / "class_queries.npz"
    if class_attention_path.exists() and class_queries_path.exists():
        class_attention = np.load(class_attention_path, allow_pickle=True)
        class_queries = np.load(class_queries_path)
        test_base.update(
            {
                "positive_score": bag_level["positive_score"].to_numpy(dtype=float),
                "negative_score": bag_level["negative_score"].to_numpy(dtype=float),
                "evidence_gap": bag_level["evidence_gap"].to_numpy(dtype=float),
                "positive_attention_weights": list(class_attention["positive_attention_weights"]),
                "negative_attention_weights": list(class_attention["negative_attention_weights"]),
                "query_pos": class_queries["query_pos"],
                "query_neg": class_queries["query_neg"],
                "loss_margin": metrics.get("loss_margin"),
                "loss_diversity": metrics.get("loss_diversity"),
                "query_pos_intra_cosine": metrics.get("query_pos_intra_cosine_mean"),
                "query_neg_intra_cosine": metrics.get("query_neg_intra_cosine_mean"),
                "query_pos_neg_cosine": metrics.get("query_pos_neg_cosine_mean"),
            }
        )
    summary_exclusions = {
        "dataset", "method", "model_family", "run_id", "seed", "accuracy", "error", "f1", "precision", "recall",
        "balanced_accuracy", "average_precision", "auc", "log_loss", "loss", "threshold_used",
        "attention_entropy_mean", "max_attention_mean", "k90_mean", "k90_ratio_mean",
    }
    summary = {key: value for key, value in metrics.items() if key not in summary_exclusions and not key.startswith("val_evaluated_")}
    return apply_threshold(val_base, 0.5), apply_threshold(test_base, 0.5), summary


def run_training_pair(
    configs: list[dict[str, Any]], args: argparse.Namespace, logger: logging.Logger
) -> None:
    all_outputs = [(config, output_for(args.output_dir, config)) for config in configs]
    pending = [(config, path) for config, path in all_outputs if not (args.resume and is_complete(path))]
    if not pending:
        logger.info("Skipping completed variants: %s", [c["method"] for c in configs])
        return
    for _, path in pending:
        if path.exists():
            raise FileExistsError(f"Experiment directory exists and will not be overwritten: {path}")
    completed_source = next((path for _, path in all_outputs if args.resume and is_complete(path)), None)
    primary_config, primary_dir = pending[0]
    if completed_source is not None:
        logger.info("Reusing saved probabilities from %s", completed_source)
        val_base, test_base, summary = load_saved_evaluations(completed_source)
    else:
        val_base, test_base, summary = train_model(
            primary_config, primary_dir, args.processed_root, args.device_resolved, args.batch_size,
            args.num_workers, args.epochs, args.patience, logger,
        )
    for config, path in pending:
        calibrated = config["method"].endswith("threshold_calibrated")
        if calibrated:
            calibration = calibrate_threshold(val_base["y_true"], val_base["y_prob"])
            val_result = apply_threshold(val_base, calibration.threshold)
            test_result = apply_threshold(test_base, calibration.threshold)
            search = calibration.search
        else:
            val_result, test_result, search = val_base, test_base, None
        save_variant_artifacts(
            path, config, val_result, test_result, summary, search,
            source_experiment_dir=(completed_source or primary_dir) if path != (completed_source or primary_dir) else None,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paired Artigo 3 MIL experiments.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHOD_CHOICES, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results_artigo3")
    parser.add_argument("--logs-dir", type=Path, default=PROJECT_ROOT / "logs_artigo3")
    parser.add_argument("--artigo2-results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--artigo2-summary", type=Path, default=None)
    parser.add_argument("--entropy-lambdas", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2])
    parser.add_argument("--entropy-modes", nargs="+", choices=ENTROPY_MODES, default=["minimize"])
    parser.add_argument("--class-aware-num-queries", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--class-aware-classifier-mode", choices=CLASSIFIER_MODES, default="evidence_difference")
    parser.add_argument("--class-aware-use-margin-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--class-aware-use-diversity-loss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--class-aware-margin-lambda", type=float, default=0.0)
    parser.add_argument("--class-aware-diversity-lambda", type=float, default=0.0)
    parser.add_argument("--class-aware-margin-value", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(value <= 0 for value in args.entropy_lambdas):
        raise ValueError("All entropy lambdas must be positive")
    if args.class_aware_margin_lambda < 0 or args.class_aware_diversity_lambda < 0 or args.class_aware_margin_value < 0:
        raise ValueError("Class-aware loss coefficients and margin value must be non-negative")
    args.device_resolved = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir(args.output_dir)
    ensure_dir(args.logs_dir)
    logger = setup_logger("run_artigo3_experiments", args.logs_dir / "artigo3_experiments.log")
    baselines = load_artigo2_baselines(args.artigo2_results_dir, args.artigo2_summary)
    failures: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for seed in args.seeds:
            groups: list[list[dict[str, Any]]] = []
            attention_methods = [m for m in args.methods if m.startswith("attention_mil")]
            if attention_methods:
                groups.append([
                    config_for(dataset, seed, method, "attention_mil", baselines[(dataset, "attention_mil")], args)
                    for method in attention_methods
                ])
            hop_original = [
                m for m in args.methods
                if m in {"hopfield_pooling_original", "hopfield_pooling_threshold_calibrated"}
            ]
            if hop_original:
                groups.append([
                    config_for(dataset, seed, method, "hopfield_pooling", baselines[(dataset, "hopfield_pooling")], args)
                    for method in hop_original
                ])
            if "hopfield_pooling_learnable_beta" in args.methods:
                groups.append([config_for(
                    dataset, seed, "hopfield_pooling_learnable_beta", "hopfield_pooling",
                    baselines[(dataset, "hopfield_pooling")], args,
                )])
            if "hopfield_pooling_entropy_regularized" in args.methods:
                for mode in args.entropy_modes:
                    for lambda_entropy in args.entropy_lambdas:
                        groups.append([config_for(
                            dataset, seed, "hopfield_pooling_entropy_regularized", "hopfield_pooling",
                            baselines[(dataset, "hopfield_pooling")], args, lambda_entropy, mode,
                        )])
            class_aware_pairs = [
                ("hopfield_pooling_class_aware_k1", "hopfield_pooling_class_aware_k1_threshold_calibrated"),
                ("hopfield_pooling_class_aware_k2", "hopfield_pooling_class_aware_k2_threshold_calibrated"),
                ("hopfield_pooling_class_aware_k4", "hopfield_pooling_class_aware_k4_threshold_calibrated"),
            ]
            for base_method, calibrated_method in class_aware_pairs:
                requested = [method for method in (base_method, calibrated_method) if method in args.methods]
                if requested:
                    groups.append([
                        class_aware_config_for(
                            dataset, seed, method, baselines[(dataset, "hopfield_pooling")], args
                        )
                        for method in requested
                    ])
            for method in [
                "hopfield_pooling_class_aware_k2_margin",
                "hopfield_pooling_class_aware_k2_margin_diversity",
                "hopfield_pooling_class_aware_custom",
            ]:
                if method in args.methods:
                    groups.append([class_aware_config_for(
                        dataset, seed, method, baselines[(dataset, "hopfield_pooling")], args
                    )])
            for configs in groups:
                try:
                    logger.info("Starting dataset=%s seed=%s variants=%s", dataset, seed, [c["method"] for c in configs])
                    run_training_pair(configs, args, logger)
                except Exception as exc:
                    failure = {"dataset": dataset, "seed": seed, "methods": [c["method"] for c in configs], "error": repr(exc)}
                    failures.append(failure)
                    logger.exception("Experiment failed: %s", failure)
                    if not args.continue_on_error:
                        raise
    pd.DataFrame(failures, columns=["dataset", "seed", "methods", "error"]).to_csv(
        args.logs_dir / "failures.csv", index=False
    )
    if failures:
        raise SystemExit(f"Finished with {len(failures)} failed training groups. See {args.logs_dir / 'failures.csv'}")
    logger.info("All Artigo 3 experiments completed successfully")


if __name__ == "__main__":
    main()
