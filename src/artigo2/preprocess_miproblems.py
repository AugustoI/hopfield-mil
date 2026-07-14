from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import arff, loadmat

from config import DATASET_INFO, DATASETS, PROCESSED_DATA_DIR, RAW_DATA_DIR
from mil_data import create_stratified_splits
from utils import ensure_dir, save_json, set_seed


SUPPORTED_SUFFIXES = {".mat", ".arff", ".zip"}


def load_mat_any(path: Path) -> dict[str, Any]:
    try:
        return {
            key: value
            for key, value in loadmat(path, squeeze_me=True, struct_as_record=False).items()
            if not key.startswith("__")
        }
    except NotImplementedError:
        result: dict[str, Any] = {}
        with h5py.File(path, "r") as h5:
            def visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    result[name] = np.array(obj)

            h5.visititems(visit)
        return result


def iter_leaf_arrays(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from iter_leaf_arrays(value, f"{path}/{key}" if path else str(key))
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for idx, value in np.ndenumerate(obj):
            yield from iter_leaf_arrays(value, f"{path}[{','.join(map(str, idx))}]")
    elif hasattr(obj, "_fieldnames"):
        for field in obj._fieldnames:
            yield from iter_leaf_arrays(getattr(obj, field), f"{path}.{field}" if path else field)
    else:
        yield path, obj


def as_numeric_array(value: Any) -> np.ndarray | None:
    if sparse.issparse(value):
        value = value.toarray()
    try:
        arr = np.asarray(value)
    except Exception:
        return None
    if arr.dtype.kind not in "biufc":
        return None
    arr = np.real(arr)
    if arr.ndim == 0:
        return None
    return arr


def normalize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).reshape(-1)
    labels = np.real(labels).astype(float)
    unique = sorted(np.unique(labels).tolist())
    if unique == [-1.0, 1.0]:
        labels = (labels > 0).astype(int)
    elif set(unique).issubset({0.0, 1.0}):
        labels = labels.astype(int)
    elif len(unique) == 2:
        labels = (labels == unique[-1]).astype(int)
    else:
        raise ValueError(f"Expected binary labels, found values: {unique[:10]}")
    return labels.astype(int)


def get_case_insensitive(data: dict[str, Any], key: str) -> Any | None:
    target = key.lower()
    for candidate, value in data.items():
        if candidate.lower() == target:
            return value
    return None


def aggregate_instance_labels_to_bags(labels: np.ndarray, bag_ids: np.ndarray) -> np.ndarray:
    labels = normalize_labels(labels)
    bag_labels = []
    for bag_id in sorted(np.unique(bag_ids).tolist()):
        values = labels[bag_ids == bag_id]
        unique = np.unique(values)
        if unique.size == 1:
            bag_labels.append(int(unique[0]))
        else:
            bag_labels.append(int(np.max(values)))
    return np.asarray(bag_labels, dtype=int)


def extract_columbia_mat(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    features = get_case_insensitive(data, "features")
    bag_ids = get_case_insensitive(data, "bag_ids")
    labels = get_case_insensitive(data, "labels")
    if features is None or bag_ids is None or labels is None:
        return None

    if sparse.issparse(features):
        features = features.toarray()
    if sparse.issparse(bag_ids):
        bag_ids = bag_ids.toarray()
    if sparse.issparse(labels):
        labels = labels.toarray()
    X = np.asarray(features, dtype=np.float32)
    bag_ids_arr = np.asarray(bag_ids).reshape(-1).astype(int)
    labels_arr = np.asarray(labels).reshape(-1)

    n_instances = len(bag_ids_arr)
    if X.ndim != 2:
        raise ValueError(f"Columbia features must be a 2D matrix, got shape {X.shape}.")
    if X.shape[0] != n_instances and X.shape[1] == n_instances:
        X = X.T
    if X.shape[0] != n_instances:
        raise ValueError(
            f"Columbia features shape {X.shape} is incompatible with {n_instances} bag_ids."
        )

    n_bags = np.unique(bag_ids_arr).size
    if len(labels_arr) == n_instances:
        bag_labels = aggregate_instance_labels_to_bags(labels_arr, bag_ids_arr)
    elif len(labels_arr) == n_bags:
        bag_labels = normalize_labels(labels_arr)
    else:
        raise ValueError(
            f"Columbia labels length {len(labels_arr)} must match number of instances "
            f"({n_instances}) or bags ({n_bags})."
        )
    return X.astype(np.float32), bag_ids_arr, bag_labels


def maybe_extract_bag_list(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    labels_candidates = []
    for path, value in iter_leaf_arrays(data):
        arr = as_numeric_array(value)
        if arr is None:
            continue
        lower = path.lower()
        if arr.ndim == 1 and any(token in lower for token in ["label", "class", "target", "y"]):
            unique = np.unique(arr)
            if 1 < unique.size <= 4:
                labels_candidates.append((path, normalize_labels(arr)))

    for path, value in iter_leaf_arrays(data):
        lower = path.lower()
        if not any(token in lower for token in ["bag", "x", "data"]):
            continue
        if isinstance(value, np.ndarray) and value.dtype == object:
            bags = []
            for item in value.reshape(-1):
                arr = as_numeric_array(item)
                if arr is None or arr.ndim != 2 or min(arr.shape) == 0:
                    bags = []
                    break
                bags.append(np.asarray(arr, dtype=np.float32))
            if bags and labels_candidates:
                labels = min(labels_candidates, key=lambda item: abs(len(item[1]) - len(bags)))[1]
                if len(labels) == len(bags):
                    return stack_bags(bags, labels)
    return None


def stack_bags(bags: list[np.ndarray], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feature_dims = [bag.shape[1] for bag in bags]
    if len(set(feature_dims)) != 1:
        transposed = [bag.T for bag in bags]
        if len(set(bag.shape[1] for bag in transposed)) == 1:
            bags = transposed
        else:
            raise ValueError("Could not infer a common feature dimension across bags.")
    X = np.vstack(bags).astype(np.float32)
    bag_ids = np.concatenate([np.full(bag.shape[0], i, dtype=int) for i, bag in enumerate(bags)])
    return X, bag_ids, labels.astype(int)


def heuristic_extract_mat(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = load_mat_any(path)
    columbia = extract_columbia_mat(data)
    if columbia is not None:
        return columbia

    bag_list = maybe_extract_bag_list(data)
    if bag_list is not None:
        X, bag_ids, labels = bag_list
        return X, bag_ids, labels

    numeric_leaves = []
    for leaf_path, value in iter_leaf_arrays(data):
        arr = as_numeric_array(value)
        if arr is not None:
            numeric_leaves.append((leaf_path, np.asarray(arr)))

    matrix_candidates = []
    vector_candidates = []
    for leaf_path, arr in numeric_leaves:
        lower = leaf_path.lower()
        if arr.ndim == 2 and min(arr.shape) > 1:
            if not any(token in lower for token in ["label", "class", "target"]):
                score = 0
                if any(token in lower for token in ["x", "data", "feature", "instance"]):
                    score += 3
                score += int(arr.shape[0] >= arr.shape[1])
                matrix_candidates.append((score, leaf_path, arr))
        if arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape):
            flat = arr.reshape(-1)
            vector_candidates.append((leaf_path, flat))

    matrix_candidates.sort(reverse=True, key=lambda item: item[0])
    for _, x_path, X in matrix_candidates:
        raw_X = np.asarray(X, dtype=np.float32)
        vector_lengths = [len(vec) for _, vec in vector_candidates]
        if raw_X.shape[0] not in vector_lengths and raw_X.shape[1] in vector_lengths:
            X = raw_X.T
        else:
            X = raw_X
        n_instances = X.shape[0]
        bag_id_options = []
        label_options = []
        for vec_path, vec in vector_candidates:
            lower = vec_path.lower()
            unique = np.unique(vec)
            if len(vec) == n_instances and any(token in lower for token in ["bag", "id"]):
                bag_id_options.append((vec_path, vec.astype(int)))
            if 1 < unique.size <= 4 and any(token in lower for token in ["label", "class", "target", "y"]):
                label_options.append((vec_path, normalize_labels(vec)))
        for bag_path, bag_ids in bag_id_options:
            n_bags = np.unique(bag_ids).size
            for label_path, labels in label_options:
                if len(labels) == n_bags:
                    return X, bag_ids, labels
                if len(labels) == n_instances:
                    bag_labels = []
                    for bag_id in sorted(np.unique(bag_ids)):
                        bag_labels.append(int(np.max(labels[bag_ids == bag_id])))
                    return X, bag_ids, np.asarray(bag_labels, dtype=int)
        if bag_id_options or label_options:
            details = {
                "X_candidate": x_path,
                "bag_id_candidates": [p for p, _ in bag_id_options],
                "label_candidates": [p for p, _ in label_options],
            }
            raise ValueError(f"Ambiguous MAT structure: {json.dumps(details, indent=2)}")
    raise ValueError(
        f"Could not extract MIL arrays from {path}. "
        "Run: python src/inspect_mil_file.py --path <file>"
    )


def load_arff_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda value: value.decode("utf-8") if isinstance(value, bytes) else value)

    lower_cols = {col.lower(): col for col in df.columns}
    bag_col = next((orig for low, orig in lower_cols.items() if "bag" in low), None)
    label_col = next((orig for low, orig in lower_cols.items() if low in {"class", "label", "target", "y"}), None)
    if bag_col is None or label_col is None:
        raise ValueError(f"Could not infer bag or label column from ARFF columns: {list(df.columns)}")

    feature_cols = [
        col for col in df.columns
        if col not in {bag_col, label_col} and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise ValueError(f"No numeric feature columns found in {path}")

    original_bag_ids = df[bag_col].to_numpy()
    unique_bags = list(dict.fromkeys(original_bag_ids.tolist()))
    bag_map = {bag_id: i for i, bag_id in enumerate(unique_bags)}
    bag_ids = np.asarray([bag_map[v] for v in original_bag_ids], dtype=int)
    X = df[feature_cols].to_numpy(dtype=np.float32)

    label_by_bag = []
    for original_id in unique_bags:
        labels = df.loc[df[bag_col] == original_id, label_col].to_numpy()
        label_by_bag.append(labels[0])
    labels = normalize_labels(np.asarray(label_by_bag))
    return X, bag_ids, labels


def load_zip_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(tmpdir)
        candidates = sorted(
            p for p in Path(tmpdir).rglob("*")
            if p.is_file() and p.suffix.lower() in {".mat", ".arff"}
        )
        if not candidates:
            raise ValueError(f"No .mat or .arff files found inside {path}")
        return load_raw_file(candidates[0])


def load_raw_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return heuristic_extract_mat(path)
    if suffix == ".arff":
        return load_arff_dataset(path)
    if suffix == ".zip":
        return load_zip_dataset(path)
    raise ValueError(f"Unsupported file type: {path}")


def remap_bags(X: np.ndarray, bag_ids: np.ndarray, bag_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_bags = sorted(np.unique(bag_ids).tolist())
    mapping = {old: new for new, old in enumerate(original_bags)}
    new_bag_ids = np.asarray([mapping[int(v)] for v in bag_ids], dtype=int)
    if len(bag_labels) == len(original_bags):
        new_labels = np.asarray(bag_labels, dtype=int)
    else:
        raise ValueError(
            f"Expected {len(original_bags)} bag labels, got {len(bag_labels)}."
        )
    nonempty = [np.sum(new_bag_ids == i) for i in range(len(original_bags))]
    if min(nonempty) <= 0:
        raise ValueError("Found empty bag after remapping.")
    return X.astype(np.float32), new_bag_ids, new_labels


def make_metadata(dataset: str, X: np.ndarray, bag_ids: np.ndarray, bag_labels: np.ndarray, source_file: Path) -> dict[str, Any]:
    bag_sizes = np.asarray([np.sum(bag_ids == bag_id) for bag_id in range(len(bag_labels))], dtype=int)
    positives = int(np.sum(bag_labels == 1))
    negatives = int(np.sum(bag_labels == 0))
    info = DATASET_INFO.get(dataset, {})
    return {
        "dataset": dataset,
        "domain": info.get("domain", "unknown"),
        "description": info.get("description", ""),
        "num_bags": int(len(bag_labels)),
        "num_instances": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "num_positive_bags": positives,
        "num_negative_bags": negatives,
        "positive_ratio": float(positives / max(len(bag_labels), 1)),
        "instances_per_bag_mean": float(np.mean(bag_sizes)),
        "instances_per_bag_median": float(np.median(bag_sizes)),
        "instances_per_bag_min": int(np.min(bag_sizes)),
        "instances_per_bag_max": int(np.max(bag_sizes)),
        "source_file": str(source_file),
    }


def find_raw_file(dataset: str, raw_root: Path) -> Path:
    dataset_dir = raw_root / dataset
    candidates = sorted(
        p for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not candidates:
        raise FileNotFoundError(
            "Real raw dataset files not found. Run src/download_mil_datasets.py first. "
            f"No supported raw file found in {dataset_dir}. "
            f"Expected one of: {sorted(SUPPORTED_SUFFIXES)}."
        )
    return candidates[0]


def preprocess_dataset(dataset: str, raw_root: Path, processed_root: Path, seed: int) -> Path:
    source_file = find_raw_file(dataset, raw_root)
    X, bag_ids, bag_labels = load_raw_file(source_file)
    bag_labels = normalize_labels(bag_labels)
    X, bag_ids, bag_labels = remap_bags(X, bag_ids, bag_labels)
    splits = create_stratified_splits(bag_labels, seed=seed)
    metadata = make_metadata(dataset, X, bag_ids, bag_labels, source_file)

    out_dir = ensure_dir(processed_root / dataset)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "bag_ids.npy", bag_ids)
    np.save(out_dir / "bag_labels.npy", bag_labels)
    save_json(splits, out_dir / "splits.json")
    save_json(metadata, out_dir / "metadata.json")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess classical MIL datasets.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--raw-root", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    for dataset in args.datasets:
        out_dir = preprocess_dataset(dataset, args.raw_root, args.processed_root, args.seed)
        print(f"Processed {dataset}: {out_dir}")


if __name__ == "__main__":
    main()
