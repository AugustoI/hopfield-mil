"""
Preprocess hyperspectral image datasets into the MIL bag format.

Formulation
-----------
Each SLIC superpixel becomes a bag.
Each pixel inside a superpixel becomes an instance (feature vector = full spectral signature).
Bag label is determined by majority vote of the labeled (non-zero ground-truth) pixels
inside the superpixel.
One binary (one-vs-rest) processed dataset is saved per class.

Output layout (one directory per binary problem)
-------------------------------------------------
data/processed/<base>_c<NN>/
    X.npy              float32  (total_instances, n_bands)
    bag_ids.npy        int      (total_instances,)
    bag_labels.npy     int      (n_bags,)   0 or 1
    splits.json        {"train": [...], "val": [...], "test": [...]}
    metadata.json
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from config import DEFAULT_SPLIT, PROCESSED_DATA_DIR
from config_hyperspectral import (
    HYPERSPECTRAL_DATASET_NAMES,
    HYPERSPECTRAL_DATASETS,
    RAW_HYPERSPECTRAL_DIR,
    binary_dataset_name,
    binary_processed_dir,
)
from utils import ensure_dir, save_json


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _try_keys(mat: dict, keys: list[str]) -> np.ndarray:
    for key in keys:
        if key in mat:
            return np.asarray(mat[key])
    available = [k for k in mat if not k.startswith("__")]
    raise KeyError(f"None of {keys} found in .mat file. Available keys: {available}")


def load_mat_image(path: Path, keys: list[str]) -> np.ndarray:
    mat = scipy.io.loadmat(str(path))
    image = _try_keys(mat, keys).astype(np.float32)
    if image.ndim != 3:
        raise ValueError(f"Expected 3-D image (H, W, C), got shape {image.shape}")
    return image


def load_mat_gt(path: Path, keys: list[str]) -> np.ndarray:
    mat = scipy.io.loadmat(str(path))
    gt = _try_keys(mat, keys).astype(np.int32)
    if gt.ndim != 2:
        raise ValueError(f"Expected 2-D ground truth (H, W), got shape {gt.shape}")
    return gt


# ---------------------------------------------------------------------------
# SLIC segmentation via PCA reduction
# ---------------------------------------------------------------------------

def _pca_rgb(image: np.ndarray, n_components: int = 3) -> np.ndarray:
    """Reduce (H, W, C) to (H, W, n_components) via PCA, scaled to [0, 1]."""
    H, W, C = image.shape
    pixels = image.reshape(-1, C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reduced = PCA(n_components=n_components).fit_transform(pixels)
    lo = reduced.min(axis=0)
    hi = reduced.max(axis=0)
    span = hi - lo
    span[span < 1e-8] = 1.0
    normalized = (reduced - lo) / span
    return normalized.reshape(H, W, n_components).astype(np.float32)


def slic_segment(image: np.ndarray, n_segments: int, compactness: float, sigma: float) -> np.ndarray:
    """Return integer superpixel map (H, W) via SLIC on a PCA-reduced image."""
    try:
        from skimage.segmentation import slic
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for SLIC segmentation. "
            "Install it with: pip install scikit-image"
        ) from exc

    image_pca = _pca_rgb(image)

    # skimage >= 0.19 uses channel_axis; older uses multichannel
    try:
        segments = slic(
            image_pca,
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            start_label=0,
            channel_axis=-1,
        )
    except TypeError:
        segments = slic(
            image_pca,
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            start_label=0,
            multichannel=True,
        )
    return segments.astype(np.int32)


# ---------------------------------------------------------------------------
# Bag construction
# ---------------------------------------------------------------------------

def build_bags(
    image: np.ndarray,
    gt: np.ndarray,
    segments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    Build MIL bags from superpixels.

    Returns
    -------
    X               float32  (total_instances, n_bands)
    bag_ids         int      (total_instances,)  0-indexed bag ID per instance
    labels_mc       int      (n_bags,)            majority class per bag (1-indexed)
    valid_seg_ids   list of original SLIC segment IDs that became bags
    """
    H, W, C = image.shape
    pixels = image.reshape(-1, C)
    flat_gt = gt.reshape(-1)
    flat_seg = segments.reshape(-1)

    unique_segs = np.unique(flat_seg)

    X_parts: list[np.ndarray] = []
    bag_id_parts: list[np.ndarray] = []
    labels_mc: list[int] = []
    valid_seg_ids: list[int] = []

    bag_counter = 0
    for seg_id in unique_segs:
        mask = flat_seg == seg_id
        instances = pixels[mask]
        seg_labels = flat_gt[mask]
        labeled = seg_labels[seg_labels > 0]

        if labeled.size == 0:
            continue

        majority_class = int(np.bincount(labeled).argmax())

        X_parts.append(instances)
        bag_id_parts.append(np.full(len(instances), bag_counter, dtype=np.int32))
        labels_mc.append(majority_class)
        valid_seg_ids.append(int(seg_id))
        bag_counter += 1

    if not X_parts:
        raise ValueError("No labeled superpixels found. Check that the ground-truth file is non-empty.")

    X = np.vstack(X_parts).astype(np.float32)
    bag_ids = np.concatenate(bag_id_parts).astype(np.int32)
    labels_mc_arr = np.asarray(labels_mc, dtype=np.int32)
    return X, bag_ids, labels_mc_arr, valid_seg_ids


# ---------------------------------------------------------------------------
# Stratified split (mirrors mil_data.create_stratified_splits)
# ---------------------------------------------------------------------------

def _stratified_split(
    bag_indices: np.ndarray,
    bag_labels: np.ndarray,
    seed: int,
    train_size: float = DEFAULT_SPLIT["train"],
    val_size: float = DEFAULT_SPLIT["val"],
    test_size: float = DEFAULT_SPLIT["test"],
) -> dict[str, list[int]]:
    counts = np.bincount(bag_labels.astype(int))
    stratify = bag_labels if counts.size >= 2 and counts.min() >= 2 else None
    train_ids, temp_ids, y_train, y_temp = train_test_split(
        bag_indices, bag_labels,
        train_size=train_size,
        random_state=seed,
        stratify=stratify,
    )
    relative_val = val_size / (val_size + test_size)
    counts_temp = np.bincount(y_temp.astype(int))
    stratify_temp = y_temp if counts_temp.size >= 2 and counts_temp.min() >= 2 else None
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


# ---------------------------------------------------------------------------
# Save one binary dataset
# ---------------------------------------------------------------------------

def save_binary_dataset(
    X: np.ndarray,
    bag_ids: np.ndarray,
    labels_mc: np.ndarray,
    target_class: int,
    class_name: str,
    base_dataset: str,
    output_dir: Path,
    extra_metadata: dict[str, Any],
    seed: int,
) -> bool:
    """
    Save one one-vs-rest binary problem.
    Returns False (and skips) if both classes are not present.
    """
    n_bags = len(labels_mc)
    bag_labels_binary = (labels_mc == target_class).astype(np.int32)
    n_pos = int(bag_labels_binary.sum())
    n_neg = int(n_bags - n_pos)

    if n_pos == 0 or n_neg == 0:
        return False

    bag_indices = np.arange(n_bags, dtype=np.int32)
    splits = _stratified_split(bag_indices, bag_labels_binary, seed=seed)

    ensure_dir(output_dir)
    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "bag_ids.npy", bag_ids)
    np.save(output_dir / "bag_labels.npy", bag_labels_binary)
    save_json(splits, output_dir / "splits.json")

    metadata: dict[str, Any] = {
        "base_dataset": base_dataset,
        "target_class": target_class,
        "class_name": class_name,
        "formulation": "one_vs_rest",
        "aggregation": "slic_superpixels",
        "n_bags": n_bags,
        "n_positive_bags": n_pos,
        "n_negative_bags": n_neg,
        "n_instances": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "split_seed": seed,
        **extra_metadata,
    }
    save_json(metadata, output_dir / "metadata.json")
    return True


# ---------------------------------------------------------------------------
# Main preprocessing entry point
# ---------------------------------------------------------------------------

def preprocess_dataset(
    base_name: str,
    raw_root: Path,
    processed_root: Path,
    seed: int,
    target_classes: list[int] | None = None,
    n_segments_override: int | None = None,
) -> list[str]:
    """
    Preprocess one hyperspectral dataset into binary MIL bags.

    Parameters
    ----------
    base_name       : key in HYPERSPECTRAL_DATASETS
    raw_root        : directory containing the raw .mat files
    processed_root  : root of the processed data (e.g. data/processed/)
    seed            : random seed for train/val/test split
    target_classes  : list of class IDs to process (default: all classes)
    n_segments_override : override default SLIC n_segments

    Returns
    -------
    List of processed dataset names that were successfully created.
    """
    cfg = HYPERSPECTRAL_DATASETS[base_name]
    dataset_raw_dir = raw_root / base_name

    image_path = dataset_raw_dir / cfg["image_file"]
    label_path = dataset_raw_dir / cfg["label_file"]

    for path in (image_path, label_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Raw file not found: {path}\n"
                f"Download the dataset and place it in {dataset_raw_dir}/"
            )

    print(f"[{base_name}] Loading image from {image_path.name} ...")
    image = load_mat_image(image_path, cfg["image_keys"])
    print(f"[{base_name}] Image shape: {image.shape}")

    print(f"[{base_name}] Loading ground truth from {label_path.name} ...")
    gt = load_mat_gt(label_path, cfg["label_keys"])
    print(f"[{base_name}] GT shape: {gt.shape}, labeled pixels: {int((gt > 0).sum())}")

    if image.shape[:2] != gt.shape:
        raise ValueError(
            f"Image spatial size {image.shape[:2]} != GT size {gt.shape}"
        )

    n_segments = n_segments_override or cfg["n_segments"]
    print(f"[{base_name}] Applying SLIC (n_segments={n_segments}, "
          f"compactness={cfg['compactness']}, sigma={cfg['sigma']}) ...")
    segments = slic_segment(image, n_segments, cfg["compactness"], cfg["sigma"])
    actual_segments = len(np.unique(segments))
    print(f"[{base_name}] Actual superpixels: {actual_segments}")

    print(f"[{base_name}] Building bags from superpixels ...")
    X, bag_ids, labels_mc, valid_seg_ids = build_bags(image, gt, segments)
    print(f"[{base_name}] Bags with labels: {len(labels_mc)}, total instances: {len(X)}")

    classes_to_process = target_classes or list(range(1, cfg["n_classes"] + 1))
    class_names = cfg.get("class_names", {})

    extra_meta = {
        "slic_n_segments_requested": n_segments,
        "slic_n_segments_actual": actual_segments,
        "slic_compactness": cfg["compactness"],
        "slic_sigma": cfg["sigma"],
        "image_shape": list(image.shape),
        "gt_shape": list(gt.shape),
        "n_classes_total": cfg["n_classes"],
        "domain": cfg.get("domain", "hyperspectral"),
        "description": cfg.get("description", ""),
    }

    created: list[str] = []
    for class_id in classes_to_process:
        class_name = class_names.get(class_id, f"class_{class_id:02d}")
        out_name = binary_dataset_name(base_name, class_id)
        out_dir = processed_root / out_name
        print(f"[{base_name}] Class {class_id:2d}/{cfg['n_classes']} "
              f"({class_name}) -> {out_name} ...", end=" ")
        ok = save_binary_dataset(
            X, bag_ids, labels_mc,
            target_class=class_id,
            class_name=class_name,
            base_dataset=base_name,
            output_dir=out_dir,
            extra_metadata=extra_meta,
            seed=seed,
        )
        if ok:
            n_pos = int((labels_mc == class_id).sum())
            n_neg = int(len(labels_mc) - n_pos)
            print(f"OK  (pos={n_pos}, neg={n_neg})")
            created.append(out_name)
        else:
            print("SKIPPED (single class)")

    return created


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess hyperspectral datasets into MIL superpixel bags."
    )
    parser.add_argument(
        "--datasets", nargs="+",
        choices=HYPERSPECTRAL_DATASET_NAMES,
        default=HYPERSPECTRAL_DATASET_NAMES,
        help="Datasets to preprocess (default: all).",
    )
    parser.add_argument(
        "--raw-root", type=Path, default=RAW_HYPERSPECTRAL_DIR,
        help="Directory containing raw .mat files, organized as <raw-root>/<dataset>/.",
    )
    parser.add_argument(
        "--processed-root", type=Path, default=PROCESSED_DATA_DIR,
        help="Root directory for processed output.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train/val/test split.",
    )
    parser.add_argument(
        "--classes", nargs="+", type=int, default=None,
        help="Specific class IDs to process (default: all classes for each dataset).",
    )
    parser.add_argument(
        "--n-segments", type=int, default=None,
        help="Override SLIC n_segments for all datasets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_created: list[str] = []
    for base_name in args.datasets:
        try:
            created = preprocess_dataset(
                base_name=base_name,
                raw_root=args.raw_root,
                processed_root=args.processed_root,
                seed=args.seed,
                target_classes=args.classes,
                n_segments_override=args.n_segments,
            )
            all_created.extend(created)
        except FileNotFoundError as exc:
            print(f"\n[ERROR] {exc}\n")
            continue

    print(f"\nDone. Created {len(all_created)} binary dataset(s):")
    for name in all_created:
        print(f"  {name}")


if __name__ == "__main__":
    main()
