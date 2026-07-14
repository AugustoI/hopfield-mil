"""
Download hyperspectral benchmark datasets.

Primary method: Kaggle (via kagglehub) — one package contains all four datasets.
Fallback: manual download from EHU/GIC (see --check mode).

Kaggle dataset: sciencelabwork/hyperspectral-image-sensing-dataset-ground-truth
Contains: Indian Pines, Salinas, Pavia University, KSC

Install dependency:
    pip install kagglehub

Usage
-----
    # Download all datasets via Kaggle (requires kagglehub):
    python -u src/download_hyperspectral_datasets.py

    # Download specific datasets:
    python -u src/download_hyperspectral_datasets.py --datasets indian_pines salinas

    # Only validate files already placed manually:
    python -u src/download_hyperspectral_datasets.py --check
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import shutil
from pathlib import Path

from config_hyperspectral import HYPERSPECTRAL_DATASET_NAMES, RAW_HYPERSPECTRAL_DIR
from utils import ensure_dir


# ---------------------------------------------------------------------------
# Kaggle dataset: maps filename → destination dataset directory
# ---------------------------------------------------------------------------

KAGGLE_DATASET = "sciencelabwork/hyperspectral-image-sensing-dataset-ground-truth"

# All files present in the Kaggle package and where to put them.
KAGGLE_FILE_MAP: dict[str, str] = {
    "Indian_pines_corrected.mat": "indian_pines",
    "Indian_pines_gt.mat":        "indian_pines",
    "Salinas_corrected.mat":      "salinas",
    "Salinas_gt.mat":             "salinas",
    "PaviaU.mat":                 "pavia_university",
    "PaviaU_gt.mat":              "pavia_university",
    "KSC.mat":                    "ksc",
    "KSC_gt.mat":                 "ksc",
}

# Expected minimum sizes for validation (MB).
# GT files are tiny integer maps; image files are compressed .mat (much smaller than raw).
EXPECTED_MIN_MB: dict[str, float] = {
    "Indian_pines_corrected.mat": 1.0,
    "Indian_pines_gt.mat":        0.0,
    "Salinas_corrected.mat":      5.0,
    "Salinas_gt.mat":             0.0,
    "PaviaU.mat":                 5.0,
    "PaviaU_gt.mat":              0.0,
    "KSC.mat":                    5.0,
    "KSC_gt.mat":                 0.0,
}

# Datasets covered by the Kaggle package (subset of HYPERSPECTRAL_DATASET_NAMES).
KAGGLE_DATASETS = {"indian_pines", "salinas", "pavia_university", "ksc"}


# ---------------------------------------------------------------------------
# Kaggle download
# ---------------------------------------------------------------------------

def _import_kagglehub():
    try:
        import kagglehub
        return kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required for automatic download.\n"
            "Install it with:  pip install kagglehub\n"
            "Or download the .mat files manually from:\n"
            "  https://www.kaggle.com/datasets/sciencelabwork/"
            "hyperspectral-image-sensing-dataset-ground-truth"
        ) from exc


def download_via_kaggle(
    datasets: list[str],
    raw_root: Path,
    skip_existing: bool,
) -> bool:
    """Download using kagglehub and distribute files to per-dataset directories."""
    requested = set(datasets) & KAGGLE_DATASETS
    if not requested:
        return True

    # Check which files are still needed.
    needed: dict[str, str] = {}
    for filename, dataset_name in KAGGLE_FILE_MAP.items():
        if dataset_name not in requested:
            continue
        dest = raw_root / dataset_name / filename
        if dest.exists() and skip_existing:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"  SKIP  {filename}  ({size_mb:.1f} MB, already exists)")
        else:
            needed[filename] = dataset_name

    if not needed:
        print("All files already present.")
        return True

    kagglehub = _import_kagglehub()
    print(f"Downloading Kaggle dataset: {KAGGLE_DATASET}")
    print("(This may take a few minutes — ~124 MB)\n")
    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"\nKaggle cache: {cache_path}")

    # Locate the .mat files inside the downloaded directory tree.
    mat_files: dict[str, Path] = {}
    for mat_path in cache_path.rglob("*.mat"):
        mat_files[mat_path.name] = mat_path

    all_ok = True
    for filename, dataset_name in needed.items():
        dest_dir = raw_root / dataset_name
        ensure_dir(dest_dir)
        dest = dest_dir / filename

        if filename not in mat_files:
            print(f"  MISS  {filename}  (not found in Kaggle download)")
            all_ok = False
            continue

        src = mat_files[filename]
        shutil.copy2(src, dest)
        size_bytes = dest.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        min_mb = EXPECTED_MIN_MB.get(filename, 0.0)
        if size_bytes == 0:
            print(f"  WARN  {filename}  empty file (0 bytes)")
            all_ok = False
        elif size_mb < min_mb:
            print(f"  WARN  {filename}  {size_mb:.2f} MB (expected > {min_mb} MB)")
            all_ok = False
        else:
            print(f"  OK    {filename}  ({size_mb:.1f} MB)  → {dest_dir.name}/")

    return all_ok


# ---------------------------------------------------------------------------
# Check mode: validate files already placed manually
# ---------------------------------------------------------------------------

def check_datasets(datasets: list[str], raw_root: Path) -> bool:
    all_ok = True
    for dataset_name in datasets:
        files_for_dataset = {
            fname: dname
            for fname, dname in KAGGLE_FILE_MAP.items()
            if dname == dataset_name
        }
        if not files_for_dataset:
            continue
        print(f"=== {dataset_name} ===")
        for filename in files_for_dataset:
            dest = raw_root / dataset_name / filename
            if dest.exists():
                size_bytes = dest.stat().st_size
                size_mb = size_bytes / (1024 * 1024)
                min_mb = EXPECTED_MIN_MB.get(filename, 0.0)
                if size_bytes == 0:
                    print(f"  WARN  {filename}  empty file")
                    all_ok = False
                elif size_mb < min_mb:
                    print(f"  WARN  {filename}  {size_mb:.2f} MB (expected > {min_mb} MB)")
                    all_ok = False
                else:
                    print(f"  OK    {filename}  {size_mb:.2f} MB")
            else:
                print(f"  MISS  {filename}  (not found at {dest})")
                all_ok = False
        print()
    return all_ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download hyperspectral datasets via Kaggle (kagglehub).\n\n"
            "Kaggle package: sciencelabwork/hyperspectral-image-sensing-dataset-ground-truth\n"
            "Contains: Indian Pines, Salinas, Pavia University, KSC\n\n"
            "Requires:  pip install kagglehub"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+",
        choices=HYPERSPECTRAL_DATASET_NAMES,
        default=["indian_pines", "salinas", "pavia_university", "ksc"],
        help="Datasets to download (default: the four available on Kaggle).",
    )
    parser.add_argument(
        "--raw-root", type=Path, default=RAW_HYPERSPECTRAL_DIR,
        help="Root directory for raw files.",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", default=True,
        help="Skip files that already exist (default: True).",
    )
    parser.add_argument(
        "--no-skip-existing", dest="skip_existing", action="store_false",
        help="Re-copy files even if they already exist.",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Only verify that files are present and non-empty. No download.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.check:
        print(f"Checking files in: {args.raw_root}\n")
        ok = check_datasets(args.datasets, args.raw_root)
        if not ok:
            print("Some files are missing. Run without --check to download them.")
            raise SystemExit(1)
        print("All files present.")
        print(f"\nNext step:\n  python -u src/preprocess_hyperspectral.py --datasets {' '.join(args.datasets)}")
        return

    print(f"Saving to: {args.raw_root}\n")
    ok = download_via_kaggle(args.datasets, args.raw_root, args.skip_existing)

    if not ok:
        print("\nSome files could not be downloaded.")
        print("Check the messages above or download manually from:")
        print("  https://www.kaggle.com/datasets/sciencelabwork/hyperspectral-image-sensing-dataset-ground-truth")
        raise SystemExit(1)

    print(f"\nAll files ready.")
    print(f"\nNext step:\n  python -u src/preprocess_hyperspectral.py --datasets {' '.join(args.datasets)}")


if __name__ == "__main__":
    main()
