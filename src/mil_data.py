from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from config import DEFAULT_SPLIT, PROCESSED_DATA_DIR
from utils import load_json


@dataclass
class MILDatasetBundle:
    loaders: dict[str, DataLoader]
    input_dim: int
    metadata: dict[str, Any]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    splits: dict[str, list[int]]


class ProcessedMILDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        bag_ids: np.ndarray,
        bag_labels: np.ndarray,
        selected_bag_ids: list[int],
        feature_mean: np.ndarray | None = None,
        feature_std: np.ndarray | None = None,
    ) -> None:
        self.X = X.astype(np.float32)
        self.bag_ids = bag_ids.astype(int)
        self.bag_labels = bag_labels.astype(int)
        self.selected_bag_ids = [int(v) for v in selected_bag_ids]
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self._bag_to_indices = {
            int(bag_id): np.flatnonzero(self.bag_ids == int(bag_id)) for bag_id in self.selected_bag_ids
        }

    def __len__(self) -> int:
        return len(self.selected_bag_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        bag_id = int(self.selected_bag_ids[idx])
        indices = self._bag_to_indices[bag_id]
        bag = self.X[indices]
        if self.feature_mean is not None and self.feature_std is not None:
            bag = (bag - self.feature_mean) / self.feature_std
        return {
            "bag": torch.from_numpy(bag.astype(np.float32)),
            "label": torch.tensor(float(self.bag_labels[bag_id]), dtype=torch.float32),
            "bag_id": bag_id,
            "bag_size": int(bag.shape[0]),
        }


def mil_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    max_len = max(item["bag"].shape[0] for item in batch)
    input_dim = batch[0]["bag"].shape[1]

    bags = torch.zeros((batch_size, max_len, input_dim), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    labels = torch.zeros((batch_size,), dtype=torch.float32)
    bag_ids: list[int] = []
    bag_sizes: list[int] = []

    for i, item in enumerate(batch):
        bag = item["bag"]
        length = bag.shape[0]
        bags[i, :length] = bag
        mask[i, :length] = True
        labels[i] = item["label"]
        bag_ids.append(int(item["bag_id"]))
        bag_sizes.append(int(item["bag_size"]))

    return {
        "bags": bags,
        "mask": mask,
        "labels": labels,
        "bag_ids": bag_ids,
        "bag_sizes": bag_sizes,
    }


def load_processed_arrays(dataset: str, processed_root: Path | str = PROCESSED_DATA_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    dataset_dir = Path(processed_root) / dataset
    required = ["X.npy", "bag_ids.npy", "bag_labels.npy", "splits.json", "metadata.json"]
    missing = [name for name in required if not (dataset_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Processed dataset not found. Run src/preprocess_miproblems.py first. "
            f"Missing processed files for dataset '{dataset}' in {dataset_dir}: {missing}."
        )

    X = np.load(dataset_dir / "X.npy")
    bag_ids = np.load(dataset_dir / "bag_ids.npy").astype(int)
    bag_labels = np.load(dataset_dir / "bag_labels.npy").astype(int)
    splits = load_json(dataset_dir / "splits.json")
    metadata = load_json(dataset_dir / "metadata.json")
    return X, bag_ids, bag_labels, splits, metadata


def create_stratified_splits(
    bag_labels: np.ndarray,
    seed: int,
    train_size: float = DEFAULT_SPLIT["train"],
    val_size: float = DEFAULT_SPLIT["val"],
    test_size: float = DEFAULT_SPLIT["test"],
) -> dict[str, list[int]]:
    bag_ids = np.arange(len(bag_labels))
    stratify = bag_labels if np.unique(bag_labels).size == 2 and min(np.bincount(bag_labels.astype(int))) >= 2 else None
    train_ids, temp_ids, y_train, y_temp = train_test_split(
        bag_ids,
        bag_labels,
        train_size=train_size,
        random_state=seed,
        stratify=stratify,
    )

    relative_val = val_size / (val_size + test_size)
    stratify_temp = y_temp if np.unique(y_temp).size == 2 and min(np.bincount(y_temp.astype(int))) >= 2 else None
    val_ids, test_ids = train_test_split(
        temp_ids,
        train_size=relative_val,
        random_state=seed,
        stratify=stratify_temp,
    )
    return {
        "train": sorted(int(v) for v in train_ids),
        "val": sorted(int(v) for v in val_ids),
        "test": sorted(int(v) for v in test_ids),
    }


def compute_feature_stats(X: np.ndarray, bag_ids: np.ndarray, train_bag_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    train_mask = np.isin(bag_ids, np.asarray(train_bag_ids, dtype=int))
    train_X = X[train_mask].astype(np.float32)
    mean = train_X.mean(axis=0)
    std = train_X.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def create_dataloaders(
    dataset: str,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
    processed_root: Path | str = PROCESSED_DATA_DIR,
) -> MILDatasetBundle:
    X, bag_ids, bag_labels, splits, metadata = load_processed_arrays(dataset, processed_root)
    splits = {key: [int(v) for v in value] for key, value in splits.items()}
    feature_mean, feature_std = compute_feature_stats(X, bag_ids, splits["train"])

    datasets = {
        split: ProcessedMILDataset(X, bag_ids, bag_labels, ids, feature_mean, feature_std)
        for split, ids in splits.items()
    }
    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=mil_collate_fn,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=mil_collate_fn,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=mil_collate_fn,
        ),
    }
    return MILDatasetBundle(
        loaders=loaders,
        input_dim=int(X.shape[1]),
        metadata=metadata,
        feature_mean=feature_mean,
        feature_std=feature_std,
        splits=splits,
    )
