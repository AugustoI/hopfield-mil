from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import re
import shutil
import tarfile
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from config import DATASETS, RAW_DATA_DIR
from utils import ensure_dir


COLUMBIA_DATASETS_PAGE = "https://www.cs.columbia.edu/~andrews/mil/datasets.html"
COLUMBIA_MATLAB_URL = (
    "https://www.cs.columbia.edu/~andrews/mil/data/"
    "MIL-Data-2002-Musk-Corel-Trec9-MATLAB.tgz"
)

DATASET_FILE_PATTERNS = {
    "tiger": [r"tiger.*matlab\.mat$", r"tiger.*\.mat$"],
    "fox": [r"fox.*matlab\.mat$", r"fox.*\.mat$"],
    "elephant": [r"elephant.*matlab\.mat$", r"elephant.*\.mat$"],
    "musk1": [r"musk1.*matlab\.mat$", r"musk1.*\.mat$"],
    "musk2": [r"musk2.*matlab\.mat$", r"musk2.*\.mat$"],
}


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._current_href: str | None = None
        self._current_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attrs_dict = dict(attrs)
        href = attrs_dict.get("href")
        if href:
            self._current_href = href
            self._current_text = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._current_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._current_href is not None:
            self.links.append((self._current_href, " ".join(self._current_text).strip()))
            self._current_href = None
            self._current_text = []


def url_extension(url: str) -> str:
    name = Path(urlparse(url).path).name.lower()
    for suffix in [".tar.gz", ".tgz", ".zip"]:
        if name.endswith(suffix):
            return suffix
    return Path(name).suffix or ".download"


def download_url(url: str, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    request = urllib.request.Request(url, headers={"User-Agent": "artigo2-mil-downloader/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        output_path.write_bytes(response.read())


def discover_matlab_archive_url(page_url: str = COLUMBIA_DATASETS_PAGE) -> str:
    request = urllib.request.Request(page_url, headers={"User-Agent": "artigo2-mil-downloader/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        html = response.read().decode("utf-8", errors="replace")

    parser = LinkParser()
    parser.feed(html)
    candidates: list[str] = []
    for href, text in parser.links:
        absolute = urljoin(page_url, href)
        haystack = f"{href} {text}".lower()
        archive_like = any(token in haystack for token in [".tgz", ".tar.gz", ".zip"])
        matlab_like = any(token in haystack for token in ["matlab", ".mat"])
        if archive_like and matlab_like:
            candidates.append(absolute)
        elif archive_like and "mil-data" in haystack:
            candidates.append(absolute)
    if not candidates:
        raise RuntimeError(
            f"Could not discover the Columbia MATLAB archive URL from {page_url}."
        )
    return candidates[0]


def extract_archive(archive_path: Path, extract_dir: Path) -> list[Path]:
    ensure_dir(extract_dir)
    extracted: list[Path] = []
    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tar:
            extract_root = extract_dir.resolve()
            for member in tar.getmembers():
                target = (extract_dir / member.name).resolve()
                if not str(target).startswith(str(extract_root)):
                    raise RuntimeError(f"Unsafe archive member path: {member.name}")
            tar.extractall(extract_dir)
    elif zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            extract_root = extract_dir.resolve()
            for member in zf.namelist():
                target = (extract_dir / member).resolve()
                if not str(target).startswith(str(extract_root)):
                    raise RuntimeError(f"Unsafe archive member path: {member}")
            zf.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported archive format: {archive_path}")

    for path in sorted(extract_dir.rglob("*")):
        if path.is_file():
            extracted.append(path)
    return extracted


def find_dataset_mat(dataset: str, extracted_files: list[Path]) -> Path | None:
    patterns = [re.compile(pattern, flags=re.IGNORECASE) for pattern in DATASET_FILE_PATTERNS[dataset]]
    mat_files = [path for path in extracted_files if path.suffix.lower() == ".mat"]
    for pattern in patterns:
        for path in mat_files:
            if pattern.search(path.name):
                return path
    return None


def prepare_raw_dirs(raw_root: Path, datasets: list[str]) -> tuple[Path, Path]:
    downloads_dir = ensure_dir(raw_root / "downloads")
    columbia_dir = ensure_dir(raw_root / "columbia")
    for dataset in datasets:
        ensure_dir(raw_root / dataset)
    return downloads_dir, columbia_dir


def download_columbia_archive(downloads_dir: Path, force: bool = False) -> tuple[Path, str]:
    tried: list[str] = []
    urls = [COLUMBIA_MATLAB_URL]
    discovered_url: str | None = None
    for url in urls:
        extension = url_extension(url)
        archive_path = downloads_dir / f"columbia_mil_matlab{extension}"
        try:
            if force or not archive_path.exists():
                print(f"Downloading Columbia MATLAB MIL archive: {url}")
                download_url(url, archive_path)
            else:
                print(f"Using existing archive: {archive_path}")
            return archive_path, url
        except Exception as exc:
            tried.append(f"{url} ({exc})")
            print(f"Direct download failed: {exc}")

    try:
        discovered_url = discover_matlab_archive_url()
        extension = url_extension(discovered_url)
        archive_path = downloads_dir / f"columbia_mil_matlab{extension}"
        if force or not archive_path.exists():
            print(f"Downloading discovered Columbia MATLAB MIL archive: {discovered_url}")
            download_url(discovered_url, archive_path)
        else:
            print(f"Using existing archive: {archive_path}")
        return archive_path, discovered_url
    except Exception as exc:
        tried.append(f"{discovered_url or COLUMBIA_DATASETS_PAGE} ({exc})")
        raise RuntimeError(
            "Could not download the real Columbia MATLAB MIL datasets. Tried:\n"
            + "\n".join(f"  - {item}" for item in tried)
        ) from exc


def copy_dataset_files(
    datasets: list[str],
    extracted_files: list[Path],
    raw_root: Path,
) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    missing: list[str] = []
    for dataset in datasets:
        source = find_dataset_mat(dataset, extracted_files)
        if source is None:
            missing.append(dataset)
            continue
        target = raw_root / dataset / source.name
        shutil.copy2(source, target)
        mapping[dataset] = target

    if missing:
        raise FileNotFoundError(
            "Some real Columbia dataset .mat files were not found after extraction: "
            + ", ".join(missing)
        )
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download real Columbia MIL MATLAB datasets.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--raw-root", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download the archive even if it already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [dataset.lower() for dataset in args.datasets]
    downloads_dir, columbia_dir = prepare_raw_dirs(args.raw_root, datasets)

    archive_path, archive_url = download_columbia_archive(downloads_dir, force=args.force)
    extracted_files = extract_archive(archive_path, columbia_dir)
    dataset_mapping = copy_dataset_files(datasets, extracted_files, args.raw_root)

    print("\nColumbia MIL download summary")
    print(f"Source URL: {archive_url}")
    print(f"Downloaded archive: {archive_path}")
    print(f"Extraction directory: {columbia_dir}")
    print("Extracted files:")
    for path in extracted_files:
        print(f"  - {path}")
    print("Dataset .mat mapping:")
    for dataset in datasets:
        print(f"  - {dataset}: {dataset_mapping[dataset]}")


if __name__ == "__main__":
    main()
