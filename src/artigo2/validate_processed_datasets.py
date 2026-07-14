from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np

from config import DATASETS, PROCESSED_DATA_DIR
from utils import load_json


REQUIRED_FILES = ["X.npy", "bag_ids.npy", "bag_labels.npy", "splits.json", "metadata.json"]


def validate_dataset(dataset: str, processed_root: Path) -> list[str]:
    errors: list[str] = []
    dataset_dir = processed_root / dataset
    missing = [name for name in REQUIRED_FILES if not (dataset_dir / name).exists()]
    if missing:
        return [
            "Processed dataset not found. Run src/preprocess_miproblems.py first. "
            f"Dataset '{dataset}' is missing files in {dataset_dir}: {missing}."
        ]

    X = np.load(dataset_dir / "X.npy")
    bag_ids = np.load(dataset_dir / "bag_ids.npy")
    bag_labels = np.load(dataset_dir / "bag_labels.npy")
    splits = load_json(dataset_dir / "splits.json")

    if X.ndim != 2:
        errors.append(f"X.npy must be 2D, got shape {X.shape}.")
    if len(bag_ids) != X.shape[0]:
        errors.append(f"bag_ids length {len(bag_ids)} does not match X instances {X.shape[0]}.")

    unique_bags = np.unique(bag_ids.astype(int))
    if len(bag_labels) != len(unique_bags):
        errors.append(
            f"bag_labels length {len(bag_labels)} does not match unique bag count {len(unique_bags)}."
        )
    expected_bags = np.arange(len(bag_labels))
    if len(unique_bags) == len(expected_bags) and not np.array_equal(unique_bags, expected_bags):
        errors.append("bag_ids must be consecutive integers starting at 0.")

    label_values = set(np.unique(bag_labels.astype(int)).tolist())
    if not label_values.issubset({0, 1}):
        errors.append(f"bag_labels must be binary 0/1, got {sorted(label_values)}.")

    required_splits = ["train", "val", "test"]
    split_sets: dict[str, set[int]] = {}
    for split in required_splits:
        values = splits.get(split)
        if not values:
            errors.append(f"split '{split}' must contain at least one bag.")
            split_sets[split] = set()
            continue
        split_set = {int(v) for v in values}
        split_sets[split] = split_set
        unknown = split_set.difference(set(expected_bags.tolist()))
        if unknown:
            errors.append(f"split '{split}' contains unknown bag ids: {sorted(unknown)}.")

    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = split_sets[left].intersection(split_sets[right])
        if overlap:
            errors.append(f"bag leakage between {left} and {right}: {sorted(overlap)}.")

    covered = set().union(*split_sets.values()) if split_sets else set()
    missing_from_splits = set(expected_bags.tolist()).difference(covered)
    if missing_from_splits:
        errors.append(f"bags missing from all splits: {sorted(missing_from_splits)}.")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate processed real MIL datasets.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_errors: dict[str, list[str]] = {}
    for dataset in args.datasets:
        errors = validate_dataset(dataset, args.processed_root)
        if errors:
            all_errors[dataset] = errors
            print(f"{dataset}: FAILED")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"{dataset}: OK")

    if all_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
