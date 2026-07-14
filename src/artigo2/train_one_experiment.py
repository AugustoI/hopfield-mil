from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from config import DATASETS, DEFAULT_HPARAMS, DEFAULT_PATIENCE, METHODS, PROCESSED_DATA_DIR, RESULTS_DIR
from logging_utils import setup_logger
from metrics import (
    aggregate_attention_summaries,
    attention_summary,
    binary_classification_metrics,
    classification_report_frame,
    confusion_matrix_frame,
)
from mil_data import create_dataloaders
from utils import count_parameters, ensure_dir, get_device, make_config_id, save_json, set_seed


def build_model(method: str, input_dim: int, args: argparse.Namespace) -> nn.Module:
    if method == "attention_mil":
        from models.attention_mil import AttentionMIL

        return AttentionMIL(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            attention_dim=args.attention_dim,
            dropout=args.dropout,
            gated_attention=args.gated_attention,
        )
    if method == "mean_pooling":
        from models.mean_pooling_mil import MeanPoolingMIL

        return MeanPoolingMIL(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
    if method == "hopfield_pooling":
        from models.hopfield_pooling_mil import HopfieldPoolingMIL

        return HopfieldPoolingMIL(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            num_heads=args.num_heads,
            num_queries=args.num_queries,
            update_steps=args.update_steps,
            scaling=args.scaling,
            normalize_patterns=args.normalize_patterns,
        )
    raise ValueError(f"Unknown method: {method}")


def forward_batch(model: nn.Module, batch: dict[str, Any], device: str, return_attention: bool = False) -> dict[str, Any]:
    bags = batch["bags"].to(device)
    mask = batch["mask"].to(device)
    labels = batch["labels"].to(device)
    output = model(bags, mask=mask, return_attention=return_attention)
    output["labels"] = labels
    output["mask"] = mask
    return output


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_items = 0
    y_true = []
    y_prob = []
    for batch in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        output = forward_batch(model, batch, device, return_attention=False)
        loss = criterion(output["logits"], output["labels"])
        loss.backward()
        optimizer.step()

        labels = output["labels"].detach().cpu().numpy()
        probs = torch.sigmoid(output["logits"]).detach().cpu().numpy()
        total_loss += float(loss.item()) * len(labels)
        total_items += len(labels)
        y_true.extend(labels.astype(int).tolist())
        y_prob.extend(probs.tolist())

    metrics, _, _ = binary_classification_metrics(np.asarray(y_true), np.asarray(y_prob))
    metrics["loss"] = float(total_loss / max(total_items, 1))
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: str,
    return_attention: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    y_true = []
    y_prob = []
    bag_ids = []
    bag_sizes = []
    attention_weights = []

    for batch in tqdm(loader, desc="eval", leave=False):
        output = forward_batch(model, batch, device, return_attention=return_attention)
        loss = criterion(output["logits"], output["labels"])
        labels = output["labels"].detach().cpu().numpy()
        probs = torch.sigmoid(output["logits"]).detach().cpu().numpy()

        total_loss += float(loss.item()) * len(labels)
        total_items += len(labels)
        y_true.extend(labels.astype(int).tolist())
        y_prob.extend(probs.tolist())
        bag_ids.extend(batch["bag_ids"])
        bag_sizes.extend(batch["bag_sizes"])

        attention = output.get("attention")
        if return_attention and isinstance(attention, torch.Tensor):
            attention = attention.detach().cpu()
            mask = batch["mask"].detach().cpu()
            for i in range(attention.shape[0]):
                attention_weights.append(attention[i, mask[i]].numpy())
        elif return_attention:
            attention_weights.extend([None] * len(labels))

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    metrics, cm, report = binary_classification_metrics(y_true_arr, y_prob_arr)
    metrics["loss"] = float(total_loss / max(total_items, 1))
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "bag_ids": np.asarray(bag_ids, dtype=int),
        "bag_sizes": np.asarray(bag_sizes, dtype=int),
        "y_true": y_true_arr,
        "y_prob": y_prob_arr,
        "y_pred": y_pred_arr,
        "attention_weights": attention_weights,
    }


def save_history(history: list[dict[str, Any]], path: Path) -> None:
    pd.DataFrame(history).to_csv(path, index=False)


def load_checkpoint(path: Path, device: str) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def prefixed(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def choose_score(metrics: dict[str, Any], early_stopping_metric: str) -> tuple[float, bool]:
    if early_stopping_metric == "val_loss":
        return -float(metrics["loss"]), True
    auc = metrics.get("auc")
    if auc is None:
        return -float(metrics["loss"]), False
    return float(auc), True


def make_bag_level_frame(eval_result: dict[str, Any]) -> pd.DataFrame:
    rows = []
    attention_rows = []
    weights = eval_result["attention_weights"]
    if not weights:
        weights = [None] * len(eval_result["bag_ids"])
    for i, bag_id in enumerate(eval_result["bag_ids"]):
        stats = attention_summary(weights[i] if i < len(weights) else None)
        attention_rows.append(stats)
        rows.append(
            {
                "bag_id": int(bag_id),
                "y_true": int(eval_result["y_true"][i]),
                "y_pred": int(eval_result["y_pred"][i]),
                "y_prob": float(eval_result["y_prob"][i]),
                "bag_size": int(eval_result["bag_sizes"][i]),
                **stats,
            }
        )
    return pd.DataFrame(rows)


def run_experiment(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_device(args.device)

    bundle = create_dataloaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        processed_root=args.processed_root,
    )

    config = vars(args).copy()
    config["device_resolved"] = device
    config["input_dim"] = bundle.input_dim
    config["metadata"] = bundle.metadata

    config_id = args.config_id or make_config_id(config)
    output_dir = Path(args.results_dir) / args.method / args.dataset / config_id
    if output_dir.exists():
        raise FileExistsError(f"Experiment directory already exists and will not be overwritten: {output_dir}")
    ensure_dir(output_dir)

    logger = setup_logger("train_one_experiment", output_dir / "experiment.log")
    logger.info("Starting experiment %s", config_id)
    logger.info("Dataset=%s method=%s device=%s", args.dataset, args.method, device)
    save_json(config, output_dir / "config.json")

    model = build_model(args.method, bundle.input_dim, args).to(device)
    num_parameters = count_parameters(model)
    logger.info("Trainable parameters: %s", num_parameters)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_score = -float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    patience_counter = 0
    history: list[dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_metrics = train_epoch(model, bundle.loaders["train"], optimizer, criterion, device)
        val_result = evaluate(model, bundle.loaders["val"], criterion, device, return_attention=False)
        val_metrics = val_result["metrics"]
        score, metric_available = choose_score(val_metrics, args.early_stopping_metric)

        row = {
            "epoch": epoch,
            "elapsed_sec": float(time.time() - epoch_start),
            "selection_score": score,
            "selection_metric_available": metric_available,
            **prefixed("train", train_metrics),
            **prefixed("val", val_metrics),
        }
        history.append(row)
        save_history(history, output_dir / "history.csv")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "feature_mean": bundle.feature_mean,
                "feature_std": bundle.feature_std,
            },
            output_dir / "model_last.pt",
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics.copy()
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "feature_mean": bundle.feature_mean,
                    "feature_std": bundle.feature_std,
                },
                output_dir / "model_best.pt",
            )
            logger.info("Epoch %03d improved validation score to %.6f", epoch, score)
        else:
            patience_counter += 1

        logger.info(
            "Epoch %03d train_loss=%.4f val_loss=%.4f val_auc=%s patience=%d/%d",
            epoch,
            train_metrics["loss"],
            val_metrics["loss"],
            val_metrics.get("auc"),
            patience_counter,
            args.patience,
        )
        if patience_counter >= args.patience:
            logger.info("Early stopping at epoch %d", epoch)
            break

    train_time_sec = float(time.time() - start_time)
    checkpoint = load_checkpoint(output_dir / "model_best.pt", device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_result = evaluate(model, bundle.loaders["test"], criterion, device, return_attention=True)
    bag_level = make_bag_level_frame(test_result)
    attention_aggregates = aggregate_attention_summaries(bag_level.to_dict("records"))

    bag_level.to_csv(output_dir / "bag_level_results.csv", index=False)
    confusion_matrix_frame(test_result["confusion_matrix"]).to_csv(output_dir / "confusion_matrix.csv")
    classification_report_frame(test_result["classification_report"]).to_csv(
        output_dir / "classification_report.csv",
        index=False,
    )
    np.savez(
        output_dir / "test_predictions.npz",
        bag_ids=test_result["bag_ids"],
        y_true=test_result["y_true"],
        y_prob=test_result["y_prob"],
        y_pred=test_result["y_pred"],
    )
    np.savez(
        output_dir / "attention_weights.npz",
        bag_ids=test_result["bag_ids"],
        attention_weights=np.asarray(test_result["attention_weights"], dtype=object),
    )

    final_metrics = {
        "dataset": args.dataset,
        "method": args.method,
        "config_id": config_id,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "selection_metric": args.early_stopping_metric,
        "selection_score": best_score,
        "train_time_sec": train_time_sec,
        "num_parameters": num_parameters,
        **{f"val_{key}": value for key, value in best_val_metrics.items()},
        **test_result["metrics"],
        **attention_aggregates,
    }
    save_json(final_metrics, output_dir / "final_metrics.json")
    logger.info("Finished experiment %s. Test AUC=%s", config_id, final_metrics.get("auc"))
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one MIL experiment.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config-id", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping-metric", choices=["val_auc", "val_loss"], default="val_auc")

    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HPARAMS["hidden_dim"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_HPARAMS["dropout"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_HPARAMS["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_HPARAMS["weight_decay"])
    parser.add_argument("--attention-dim", type=int, default=DEFAULT_HPARAMS["attention_dim"])
    parser.add_argument("--gated-attention", action=argparse.BooleanOptionalAction, default=DEFAULT_HPARAMS["gated_attention"])
    parser.add_argument("--num-heads", type=int, default=DEFAULT_HPARAMS["num_heads"])
    parser.add_argument("--num-queries", type=int, default=DEFAULT_HPARAMS["num_queries"])
    parser.add_argument("--update-steps", type=int, default=DEFAULT_HPARAMS["update_steps"])
    parser.add_argument("--scaling", type=float, default=DEFAULT_HPARAMS["scaling"])
    parser.add_argument("--normalize-patterns", action=argparse.BooleanOptionalAction, default=DEFAULT_HPARAMS["normalize_patterns"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
