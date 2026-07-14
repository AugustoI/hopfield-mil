from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.io import loadmat


def describe(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    if hasattr(value, "_fieldnames"):
        return f"mat_struct fields={value._fieldnames}"
    return type(value).__name__


def walk(value: Any, prefix: str = "", depth: int = 0, max_depth: int = 8) -> None:
    indent = "  " * depth
    if depth > max_depth:
        print(f"{indent}{prefix}: ...")
        return
    print(f"{indent}{prefix or '<root>'}: {describe(value)}")
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).startswith("__"):
                continue
            walk(item, str(key), depth + 1, max_depth)
    elif hasattr(value, "_fieldnames"):
        for field in value._fieldnames:
            walk(getattr(value, field), field, depth + 1, max_depth)
    elif isinstance(value, np.ndarray) and value.dtype == object:
        for idx, item in list(np.ndenumerate(value))[:20]:
            walk(item, f"{prefix}[{','.join(map(str, idx))}]", depth + 1, max_depth)


def inspect_mat(path: Path) -> None:
    print(f"MAT file: {path}")
    try:
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        walk(data)
    except NotImplementedError:
        print("Detected HDF5/v7.3 MAT file.")
        with h5py.File(path, "r") as h5:
            def visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    print(f"{name}: dataset shape={obj.shape} dtype={obj.dtype}")
                else:
                    print(f"{name}: group")

            h5.visititems(visit)


def inspect_arff(path: Path) -> None:
    from scipy.io import arff

    data, meta = arff.loadarff(path)
    print(f"ARFF file: {path}")
    print(f"rows={len(data)}")
    print("attributes:")
    for name in meta.names():
        print(f"  {name}: {meta[name]}")


def inspect_zip(path: Path) -> None:
    print(f"ZIP file: {path}")
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            print(f"  {info.filename} size={info.file_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw MIL files.")
    parser.add_argument("--path", type=Path, required=True)
    args = parser.parse_args()

    suffix = args.path.suffix.lower()
    if suffix == ".mat":
        inspect_mat(args.path)
    elif suffix == ".arff":
        inspect_arff(args.path)
    elif suffix == ".zip":
        inspect_zip(args.path)
    else:
        raise SystemExit(f"Unsupported file type: {args.path}")


if __name__ == "__main__":
    main()
