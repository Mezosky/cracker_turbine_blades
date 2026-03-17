#!/usr/bin/env python3
"""Prepare reproducible YOLO train/val/test splits from local or DTU sources."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import IMAGE_EXTENSIONS


@dataclass
class SplitStats:
    images: int = 0
    positives: int = 0
    negatives: int = 0
    generated_patches: int = 0
    missing_images: int = 0
    missing_labels: int = 0
    written_rows: int = 0
    malformed_rows: int = 0
    invalid_box_rows: int = 0
    skipped_class_rows: int = 0


@dataclass
class DownloadStats:
    total_files: int = 0
    total_bytes: int = 0
    downloaded_files: int = 0
    downloaded_bytes: int = 0
    skipped_existing_files: int = 0
    failed_files: int = 0


@dataclass
class CleaningStats:
    label_rows_dropped_min_area: int = 0
    label_rows_dropped_tiny_border: int = 0
    train_positive_images_dropped_low_std: int = 0
    train_negative_images_dropped_low_std: int = 0
    train_negative_images_dropped_ratio_cap: int = 0


def parse_args() -> argparse.Namespace:
    """Parse CLI options for dataset preparation and optional cleaning."""
    parser = argparse.ArgumentParser(
        description="Prepare train/val/test splits in YOLO format from flat-YOLO or DTU COCO annotations."
    )
    parser.add_argument(
        "--source-mode",
        type=str,
        default="flat_yolo",
        choices=["flat_yolo", "dtu_annotations"],
        help="Dataset source mode. flat_yolo keeps existing behavior.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help=(
            "Source dataset root containing images/ and labels/ (flat_yolo). "
            "In dtu_annotations mode, this is used to resolve sibling default paths."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output dataset root (default: ./data).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--class-mode",
        type=str,
        default="merge_0_1_to_0",
        choices=["merge_0_1_to_0", "identity"],
        help="Class remapping mode (flat_yolo mode only).",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=0.0,
        help="Drop YOLO rows with normalized area below this threshold across all splits.",
    )
    parser.add_argument(
        "--tiny-border-box-area",
        type=float,
        default=0.0,
        help=(
            "Drop YOLO rows only when their normalized area is below this value and they touch "
            "the image border within --border-margin."
        ),
    )
    parser.add_argument(
        "--border-margin",
        type=float,
        default=0.0,
        help="Border margin used by --tiny-border-box-area filtering.",
    )
    parser.add_argument(
        "--min-train-positive-image-std",
        type=float,
        default=None,
        help="Drop train positive images whose grayscale standard deviation is below this value.",
    )
    parser.add_argument(
        "--min-train-negative-image-std",
        type=float,
        default=None,
        help="Drop train negative images whose grayscale standard deviation is below this value.",
    )
    parser.add_argument(
        "--max-train-negative-ratio",
        type=float,
        default=None,
        help=(
            "Cap train negatives to positives * ratio after cleaning. "
            "Validation/test splits are left unchanged."
        ),
    )

    parser.add_argument(
        "--dtu-repo-url",
        type=str,
        default="https://github.com/imadgohar/DTU-annotations",
        help="DTU annotations git URL (dtu_annotations mode).",
    )
    parser.add_argument(
        "--dtu-root",
        type=Path,
        default=None,
        help=(
            "Where to clone/pull DTU annotations repo. "
            "Default: <source-root-parent>/DTU-annotations if --source-root is set, "
            "otherwise ./datasets/DTU-annotations."
        ),
    )
    parser.add_argument(
        "--dtu-refresh",
        action="store_true",
        help="If DTU repo exists, run git pull --ff-only before processing.",
    )
    parser.add_argument(
        "--dtu-variant",
        type=str,
        default="reannotation_d3",
        choices=["annotations_1024", "reannotation_d2", "reannotation_d3"],
        help="Which DTU split JSON set to use.",
    )
    parser.add_argument(
        "--dtu-images-root",
        type=Path,
        default=None,
        help=(
            "Directory containing source images referenced by DTU JSONs. "
            "If omitted, images are downloaded to a default local DTU images folder."
        ),
    )
    parser.add_argument(
        "--dtu-crack-category",
        type=str,
        default="LE;CR",
        help="DTU category name to map into class 0 (single class: cracker).",
    )
    parser.add_argument(
        "--dtu-dataset-id",
        type=str,
        default="hd96prn3nc",
        help="Mendeley DTU dataset id used to fetch source images.",
    )
    parser.add_argument(
        "--dtu-download-workers",
        type=int,
        default=8,
        help="Parallel worker count for DTU image downloads.",
    )
    parser.add_argument(
        "--dtu-timeout-seconds",
        type=int,
        default=120,
        help="HTTP timeout in seconds for DTU metadata and image downloads.",
    )
    parser.add_argument(
        "--dtu-max-download-files",
        type=int,
        default=None,
        help="Optional cap for image downloads (debug/testing).",
    )
    parser.add_argument(
        "--dtu-overwrite-images",
        action="store_true",
        help="Redownload image files even when size-matching local files exist.",
    )
    parser.set_defaults(dtu_download_images=True)
    parser.add_argument(
        "--dtu-download-images",
        dest="dtu_download_images",
        action="store_true",
        help="Download all DTU images from Mendeley before conversion (default: enabled).",
    )
    parser.add_argument(
        "--no-dtu-download-images",
        dest="dtu_download_images",
        action="store_false",
        help="Disable DTU image downloading and use existing --dtu-images-root only.",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Validate that split ratios are non-negative and sum to one."""
    for name, ratio in (
        ("train", train_ratio),
        ("val", val_ratio),
        ("test", test_ratio),
    ):
        if ratio < 0:
            raise ValueError(f"{name}_ratio must be non-negative")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0 (got {ratio_sum:.6f}).")


def validate_cleaning_args(args: argparse.Namespace) -> None:
    """Validate the optional dataset-cleaning arguments."""
    if args.min_box_area < 0:
        raise ValueError("--min-box-area must be non-negative")
    if args.tiny_border_box_area < 0:
        raise ValueError("--tiny-border-box-area must be non-negative")
    if args.border_margin < 0 or args.border_margin >= 0.5:
        raise ValueError("--border-margin must be in [0.0, 0.5)")
    if args.tiny_border_box_area > 0 and args.border_margin <= 0:
        raise ValueError("--border-margin must be > 0 when --tiny-border-box-area is used")
    if args.min_train_positive_image_std is not None and args.min_train_positive_image_std < 0:
        raise ValueError("--min-train-positive-image-std must be non-negative")
    if args.min_train_negative_image_std is not None and args.min_train_negative_image_std < 0:
        raise ValueError("--min-train-negative-image-std must be non-negative")
    if args.max_train_negative_ratio is not None and args.max_train_negative_ratio < 0:
        raise ValueError("--max-train-negative-ratio must be non-negative")


def collect_images(images_dir: Path) -> list[Path]:
    """Collect supported image files from a directory tree."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    image_paths = [
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_paths = sorted(image_paths)

    if not image_paths:
        raise RuntimeError(f"No image files found in: {images_dir}")

    return image_paths


def split_images(
    image_paths: list[Path],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Path]]:
    """Split image paths into deterministic train/val/test buckets."""
    del test_ratio  # derived by remainder

    shuffled = list(image_paths)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def remap_label_row(
    line: str,
    class_mode: str,
) -> tuple[str | None, str]:
    """Map one source YOLO row into the target single-class scheme."""
    parts = line.strip().split()
    if len(parts) != 5:
        return None, "malformed"

    try:
        raw_class = float(parts[0])
        class_id = int(raw_class)
        xc, yc, w, h = [float(value) for value in parts[1:]]
    except ValueError:
        return None, "malformed"

    if raw_class != class_id:
        return None, "malformed"

    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
        return None, "invalid_box"

    if class_mode == "merge_0_1_to_0":
        if class_id not in (0, 1):
            return None, "skipped_class"
        mapped_class = 0
    else:
        if class_id < 0:
            return None, "skipped_class"
        mapped_class = class_id

    mapped = f"{mapped_class} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
    return mapped, "ok"


def reset_output_dirs(output_root: Path) -> None:
    """Recreate the output ``images/`` and ``labels/`` split directories."""
    images_root = output_root / "images"
    labels_root = output_root / "labels"

    if images_root.exists():
        shutil.rmtree(images_root)
    if labels_root.exists():
        shutil.rmtree(labels_root)

    for split in ("train", "val", "test"):
        (images_root / split).mkdir(parents=True, exist_ok=True)
        (labels_root / split).mkdir(parents=True, exist_ok=True)


def parse_yolo_row(row: str) -> tuple[int, float, float, float, float] | None:
    """Parse one normalized YOLO row into numeric components."""
    parts = row.strip().split()
    if len(parts) != 5:
        return None
    try:
        class_id = int(float(parts[0]))
        xc, yc, width, height = [float(value) for value in parts[1:]]
    except ValueError:
        return None
    return class_id, xc, yc, width, height


def is_border_box(xc: float, yc: float, width: float, height: float, margin: float) -> bool:
    """Return whether a normalized box touches the image border within a margin."""
    if margin <= 0:
        return False
    x1 = xc - (width / 2.0)
    y1 = yc - (height / 2.0)
    x2 = xc + (width / 2.0)
    y2 = yc + (height / 2.0)
    return x1 < margin or y1 < margin or x2 > (1.0 - margin) or y2 > (1.0 - margin)


def filter_yolo_rows(
    rows: list[str],
    min_box_area: float,
    tiny_border_box_area: float,
    border_margin: float,
    cleaning_stats: CleaningStats,
) -> list[str]:
    """Filter noisy YOLO rows while updating cleaning counters."""
    kept_rows: list[str] = []
    for row in rows:
        parsed = parse_yolo_row(row)
        if parsed is None:
            kept_rows.append(row)
            continue

        _, xc, yc, width, height = parsed
        area = width * height
        if min_box_area > 0 and area < min_box_area:
            cleaning_stats.label_rows_dropped_min_area += 1
            continue

        if (
            tiny_border_box_area > 0
            and area < tiny_border_box_area
            and is_border_box(xc=xc, yc=yc, width=width, height=height, margin=border_margin)
        ):
            cleaning_stats.label_rows_dropped_tiny_border += 1
            continue

        kept_rows.append(row)

    return kept_rows


def find_image_for_label(label_path: Path, images_dir: Path, labels_dir: Path) -> Path | None:
    """Resolve the matching image path for a prepared label file."""
    relative_stem = label_path.relative_to(labels_dir).with_suffix("")
    for extension in sorted(IMAGE_EXTENSIONS):
        candidate = images_dir / relative_stem.with_suffix(extension)
        if candidate.exists():
            return candidate
    return None


def grayscale_std(image_path: Path) -> float:
    """Compute grayscale standard deviation for image-quality filtering."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for image-quality-aware dataset cleaning.") from exc

    with Image.open(image_path) as image:
        grayscale = image.convert("L")
        histogram = grayscale.histogram()

    pixel_count = sum(histogram)
    if pixel_count == 0:
        return 0.0

    mean_value = sum(index * count for index, count in enumerate(histogram)) / pixel_count
    variance = (
        sum(((index - mean_value) ** 2) * count for index, count in enumerate(histogram))
        / pixel_count
    )
    return variance**0.5


def write_label_rows(label_path: Path, rows: list[str]) -> None:
    """Write normalized YOLO rows back to a label file."""
    label_path.write_text(
        "\n".join(rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def unlink_sample(image_path: Path | None, label_path: Path) -> None:
    """Delete a prepared image-label pair when a sample is pruned."""
    if image_path is not None and image_path.exists():
        image_path.unlink()
    if label_path.exists():
        label_path.unlink()


def apply_output_cleaning(
    output_root: Path,
    seed: int,
    min_box_area: float,
    tiny_border_box_area: float,
    border_margin: float,
    min_train_positive_image_std: float | None,
    min_train_negative_image_std: float | None,
    max_train_negative_ratio: float | None,
) -> CleaningStats:
    """Apply optional label- and image-level cleaning rules to the prepared dataset."""
    cleaning_stats = CleaningStats()
    labels_root = output_root / "labels"
    images_root = output_root / "images"

    if min_box_area > 0 or tiny_border_box_area > 0:
        for split in ("train", "val", "test"):
            split_labels_dir = labels_root / split
            if not split_labels_dir.exists():
                continue
            for label_path in sorted(split_labels_dir.rglob("*.txt")):
                rows = [
                    line.strip()
                    for line in label_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if not rows:
                    continue
                filtered_rows = filter_yolo_rows(
                    rows=rows,
                    min_box_area=min_box_area,
                    tiny_border_box_area=tiny_border_box_area,
                    border_margin=border_margin,
                    cleaning_stats=cleaning_stats,
                )
                if filtered_rows != rows:
                    write_label_rows(label_path, filtered_rows)

    train_labels_dir = labels_root / "train"
    train_images_dir = images_root / "train"

    if train_labels_dir.exists() and (
        min_train_positive_image_std is not None or min_train_negative_image_std is not None
    ):
        for label_path in sorted(train_labels_dir.rglob("*.txt")):
            image_path = find_image_for_label(
                label_path=label_path,
                images_dir=train_images_dir,
                labels_dir=train_labels_dir,
            )
            if image_path is None or not image_path.exists():
                continue

            rows = [
                line.strip()
                for line in label_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            is_positive = bool(rows)
            threshold = (
                min_train_positive_image_std if is_positive else min_train_negative_image_std
            )
            if threshold is None:
                continue

            if grayscale_std(image_path) < threshold:
                unlink_sample(image_path=image_path, label_path=label_path)
                if is_positive:
                    cleaning_stats.train_positive_images_dropped_low_std += 1
                else:
                    cleaning_stats.train_negative_images_dropped_low_std += 1

    if train_labels_dir.exists() and max_train_negative_ratio is not None:
        positive_labels: list[Path] = []
        negative_labels: list[Path] = []
        for label_path in sorted(train_labels_dir.rglob("*.txt")):
            has_rows = bool(label_path.read_text(encoding="utf-8").strip())
            if has_rows:
                positive_labels.append(label_path)
            else:
                negative_labels.append(label_path)

        positive_count = len(positive_labels)
        if positive_count > 0:
            max_negatives = int(positive_count * max_train_negative_ratio)
            if len(negative_labels) > max_negatives:
                rng = random.Random(seed)
                selected_negatives = list(negative_labels)
                rng.shuffle(selected_negatives)
                for label_path in selected_negatives[max_negatives:]:
                    image_path = find_image_for_label(
                        label_path=label_path,
                        images_dir=train_images_dir,
                        labels_dir=train_labels_dir,
                    )
                    unlink_sample(image_path=image_path, label_path=label_path)
                    cleaning_stats.train_negative_images_dropped_ratio_cap += 1

    return cleaning_stats


def refresh_output_split_counts(
    output_root: Path,
    split_stats: dict[str, SplitStats],
) -> None:
    """Refresh split counters after post-processing removes prepared samples."""
    for split in ("train", "val", "test"):
        image_dir = output_root / "images" / split
        label_dir = output_root / "labels" / split
        stats = split_stats[split]

        stats.images = 0
        if image_dir.exists():
            stats.images = len(
                [
                    path
                    for path in image_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ]
            )
        stats.positives = 0
        stats.negatives = 0
        stats.written_rows = 0

        if not label_dir.exists():
            continue

        for label_path in label_dir.rglob("*.txt"):
            row_count = len(
                [
                    line
                    for line in label_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            )
            stats.written_rows += row_count
            if row_count > 0:
                stats.positives += 1
            else:
                stats.negatives += 1


def process_split_flat(
    split: str,
    split_images_list: list[Path],
    source_images_dir: Path,
    source_labels_dir: Path,
    output_root: Path,
    class_mode: str,
) -> SplitStats:
    """Copy and remap one flat-YOLO split into the output structure."""
    stats = SplitStats()

    out_images_dir = output_root / "images" / split
    out_labels_dir = output_root / "labels" / split

    for image_path in split_images_list:
        stats.images += 1
        relative = image_path.relative_to(source_images_dir)

        out_image = out_images_dir / relative
        out_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, out_image)

        source_label = source_labels_dir / relative.with_suffix(".txt")
        out_label = out_labels_dir / relative.with_suffix(".txt")
        out_label.parent.mkdir(parents=True, exist_ok=True)

        mapped_rows: list[str] = []
        if source_label.exists():
            for raw_line in source_label.read_text(encoding="utf-8").splitlines():
                clean_line = raw_line.strip()
                if not clean_line:
                    continue

                mapped, status = remap_label_row(clean_line, class_mode)
                if status == "ok" and mapped is not None:
                    mapped_rows.append(mapped)
                elif status == "malformed":
                    stats.malformed_rows += 1
                elif status == "invalid_box":
                    stats.invalid_box_rows += 1
                elif status == "skipped_class":
                    stats.skipped_class_rows += 1
        else:
            stats.missing_labels += 1

        out_label.write_text(
            "\n".join(mapped_rows) + ("\n" if mapped_rows else ""),
            encoding="utf-8",
        )

        stats.written_rows += len(mapped_rows)
        if mapped_rows:
            stats.positives += 1
        else:
            stats.negatives += 1

    return stats


PATCH_NAME_PATTERN = re.compile(r"^(?P<base>.+)_(?P<row>\d+)_(?P<col>\d+)(?P<ext>\.[^.]+)$")


def fetch_json_url(url: str, timeout_seconds: int) -> dict:
    """Fetch and decode a JSON document from an HTTP endpoint."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "naval-things/prepare-dataset"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = response.read().decode("utf-8")
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from: {url}")
    return data


def fetch_dtu_dataset_metadata(dataset_id: str, timeout_seconds: int) -> dict:
    """Fetch DTU dataset metadata from the Mendeley public API."""
    url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}"
    return fetch_json_url(url=url, timeout_seconds=timeout_seconds)


def resolve_default_dtu_images_root(source_root: Path | None, dataset_id: str) -> Path:
    """Choose the default local cache directory for downloaded DTU images."""
    folder_name = f"DTU-images-{dataset_id}"
    if source_root is not None:
        return source_root.resolve().parent / folder_name
    return (Path("datasets") / folder_name).resolve()


def download_dtu_images(
    dataset_id: str,
    images_root: Path,
    timeout_seconds: int,
    workers: int,
    overwrite_images: bool,
    max_download_files: int | None = None,
) -> DownloadStats:
    """Download DTU source images into a reusable local cache."""
    metadata = fetch_dtu_dataset_metadata(
        dataset_id=dataset_id,
        timeout_seconds=timeout_seconds,
    )
    files = metadata.get("files", [])
    if not isinstance(files, list):
        raise ValueError("Unexpected DTU metadata: 'files' must be a list")

    image_entries = [
        file_entry
        for file_entry in files
        if Path(str(file_entry.get("filename", ""))).suffix.lower() in IMAGE_EXTENSIONS
    ]
    if max_download_files is not None:
        image_entries = image_entries[:max_download_files]

    images_root.mkdir(parents=True, exist_ok=True)

    stats = DownloadStats()
    stats.total_files = len(image_entries)
    stats.total_bytes = sum(int(file_entry.get("size", 0) or 0) for file_entry in image_entries)

    if stats.total_files == 0:
        return stats

    worker_count = max(1, workers)
    print(
        f"Downloading DTU images: {stats.total_files} files "
        f"to {images_root} (workers={worker_count})"
    )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                download_one_dtu_file,
                file_entry=file_entry,
                images_root=images_root,
                timeout_seconds=timeout_seconds,
                overwrite_images=overwrite_images,
            )
            for file_entry in image_entries
        ]

        for index, future in enumerate(as_completed(futures), start=1):
            status, bytes_count, message = future.result()
            if status == "downloaded":
                stats.downloaded_files += 1
                stats.downloaded_bytes += bytes_count
            elif status == "skipped":
                stats.skipped_existing_files += 1
            else:
                stats.failed_files += 1
                print(f"[download-failed] {message}")

            if index % 50 == 0 or index == stats.total_files:
                print(
                    f"  progress: {index}/{stats.total_files} "
                    f"(downloaded={stats.downloaded_files}, skipped={stats.skipped_existing_files}, failed={stats.failed_files})"
                )

    return stats


def download_one_dtu_file(
    file_entry: dict,
    images_root: Path,
    timeout_seconds: int,
    overwrite_images: bool,
) -> tuple[str, int, str]:
    """Download one DTU image file and return a status tuple."""
    filename = str(file_entry.get("filename", "")).strip()
    if not filename:
        return "failed", 0, "Missing filename in metadata entry"
    file_id = str(file_entry.get("id", "")).strip()
    if not file_id:
        return "failed", 0, f"Missing file id for {filename}"

    content_details = file_entry.get("content_details", {})
    if not isinstance(content_details, dict):
        return "failed", 0, f"Missing content_details for {filename}"

    download_url = str(content_details.get("download_url", "")).strip()
    if not download_url:
        return "failed", 0, f"Missing download_url for {filename}"

    expected_size = int(file_entry.get("size", 0) or content_details.get("size", 0) or 0)
    destination = images_root / file_id / Path(filename).name
    temp_destination = destination.with_suffix(destination.suffix + ".part")

    if destination.exists() and not overwrite_images:
        if expected_size <= 0 or destination.stat().st_size == expected_size:
            return "skipped", destination.stat().st_size, filename

    destination.parent.mkdir(parents=True, exist_ok=True)

    last_error = ""
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(
                download_url,
                headers={"User-Agent": "naval-things/prepare-dataset"},
            )
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                with temp_destination.open("wb") as handle:
                    shutil.copyfileobj(response, handle)

            downloaded_size = temp_destination.stat().st_size
            if expected_size > 0 and downloaded_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {filename}: {downloaded_size} != {expected_size}"
                )
            temp_destination.replace(destination)
            return "downloaded", downloaded_size, filename
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            try:
                if temp_destination.exists():
                    temp_destination.unlink()
            except OSError:
                pass
            time.sleep(min(2**attempt, 8))

    return "failed", 0, f"{filename}: {last_error}"


def parse_patch_reference(file_name: str) -> tuple[str, int, int, str] | None:
    """Parse a DTU patch filename into base image name and patch indices."""
    match = PATCH_NAME_PATTERN.match(Path(file_name).name)
    if match is None:
        return None
    return (
        match.group("base"),
        int(match.group("row")),
        int(match.group("col")),
        match.group("ext"),
    )


def resolve_patch_base_image(
    file_name: str,
    image_index: dict[str, Path],
) -> tuple[Path, int, int] | None:
    """Resolve the source full image for a DTU patch-style filename."""
    parsed = parse_patch_reference(file_name)
    if parsed is None:
        return None

    base, row_idx, col_idx, ext = parsed
    candidate_names = [f"{base}{ext}"] + [f"{base}{suffix}" for suffix in sorted(IMAGE_EXTENSIONS)]
    for candidate in candidate_names:
        base_image = image_index.get(candidate.lower())
        if base_image is not None:
            return base_image, row_idx, col_idx
    return None


def write_generated_patch_image(
    file_name: str,
    image_index: dict[str, Path],
    out_image: Path,
    patch_size: int = 1024,
) -> bool:
    """Generate a DTU patch image from a full-resolution source image."""
    base_match = resolve_patch_base_image(
        file_name=file_name,
        image_index=image_index,
    )
    if base_match is None:
        return False

    base_image_path, row_idx, col_idx = base_match
    x0 = col_idx * patch_size
    y0 = row_idx * patch_size
    x1 = x0 + patch_size
    y1 = y0 + patch_size

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for generating DTU patch images from full-resolution images."
        ) from exc

    with Image.open(base_image_path) as image:
        rgb_image = image.convert("RGB")
        left = max(0, x0)
        top = max(0, y0)
        right = min(rgb_image.width, x1)
        bottom = min(rgb_image.height, y1)

        if right <= left or bottom <= top:
            return False

        patch = Image.new("RGB", (patch_size, patch_size))
        crop = rgb_image.crop((left, top, right, bottom))
        patch.paste(crop, (0, 0))

        out_image.parent.mkdir(parents=True, exist_ok=True)
        if out_image.suffix.lower() in {".jpg", ".jpeg"}:
            patch.save(out_image, quality=95)
        else:
            patch.save(out_image)

    return True


def run_git_command(args: list[str]) -> None:
    """Run a git command and raise a helpful error on failure."""
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        detail = stderr if stderr else stdout
        raise RuntimeError(f"Command failed: {' '.join(args)}\n{detail}")


def ensure_dtu_repo(
    dtu_root: Path,
    dtu_repo_url: str,
    refresh: bool,
) -> Path:
    """Clone or refresh the DTU annotations repository."""
    if dtu_root.exists():
        if not (dtu_root / ".git").exists():
            raise RuntimeError(
                f"DTU root exists but is not a git repo: {dtu_root}. "
                "Choose another --dtu-root path."
            )
        if refresh:
            run_git_command(["git", "-C", str(dtu_root), "pull", "--ff-only"])
    else:
        dtu_root.parent.mkdir(parents=True, exist_ok=True)
        run_git_command(["git", "clone", "--depth", "1", dtu_repo_url, str(dtu_root)])
    return dtu_root


def resolve_dtu_json_paths(dtu_root: Path, dtu_variant: str) -> dict[str, Path]:
    """Resolve DTU split JSON files for the requested annotation variant."""
    if dtu_variant == "annotations_1024":
        mapping = {
            "train": dtu_root / "annotations" / "train1024-s.json",
            "val": dtu_root / "annotations" / "val1024-s.json",
            "test": dtu_root / "annotations" / "test1024-s.json",
        }
    elif dtu_variant == "reannotation_d2":
        mapping = {
            "train": dtu_root / "re-annotation" / "D2" / "train.json",
            "val": dtu_root / "re-annotation" / "D2" / "val.json",
            "test": dtu_root / "re-annotation" / "D2" / "test.json",
        }
    elif dtu_variant == "reannotation_d3":
        mapping = {
            "train": dtu_root / "re-annotation" / "D3" / "train.json",
            "val": dtu_root / "re-annotation" / "D3" / "val.json",
            "test": dtu_root / "re-annotation" / "D3" / "test.json",
        }
    else:
        raise ValueError(f"Unsupported dtu_variant: {dtu_variant}")

    missing = [path for path in mapping.values() if not path.exists()]
    if missing:
        lines = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing DTU split JSON files:\n{lines}")

    return mapping


def build_image_name_index(images_root: Path) -> tuple[dict[str, Path], int]:
    """Index image files by lowercase basename for fast DTU lookup."""
    image_paths = collect_images(images_root)
    nested_paths = [path for path in image_paths if path.parent != images_root]
    if nested_paths:
        image_paths = nested_paths

    index: dict[str, Path] = {}
    duplicate_name_count = 0

    for image_path in image_paths:
        key = image_path.name.lower()
        if key in index:
            duplicate_name_count += 1
            continue
        index[key] = image_path

    return index, duplicate_name_count


def select_crack_category_ids(categories: list[dict], crack_category_name: str) -> set[int]:
    """Select crack category ids from DTU category metadata."""
    target = crack_category_name.strip().lower()
    exact_match_ids: set[int] = set()

    for category in categories:
        try:
            category_id = int(category.get("id"))
        except (TypeError, ValueError):
            continue
        category_name = str(category.get("name", "")).strip().lower()
        if category_name == target:
            exact_match_ids.add(category_id)

    if exact_match_ids:
        return exact_match_ids

    fallback_ids: set[int] = set()
    for category in categories:
        try:
            category_id = int(category.get("id"))
        except (TypeError, ValueError):
            continue
        category_name = str(category.get("name", "")).strip().lower()
        if "cr" in category_name:
            fallback_ids.add(category_id)

    return fallback_ids


def resolve_dtu_image_path(
    file_name: str,
    images_root: Path,
    image_index: dict[str, Path],
) -> Path | None:
    """Resolve a DTU image path from JSON metadata and the local image index."""
    direct_candidate = (images_root / file_name).resolve()
    if direct_candidate.exists():
        return direct_candidate

    basename = Path(file_name).name.lower()
    return image_index.get(basename)


def coco_bbox_to_yolo(
    bbox: list[float],
    image_width: float,
    image_height: float,
) -> tuple[str | None, str]:
    """Convert one COCO bbox into a normalized YOLO row."""
    if len(bbox) != 4:
        return None, "malformed"

    try:
        x, y, width, height = [float(value) for value in bbox]
        img_w = float(image_width)
        img_h = float(image_height)
    except (TypeError, ValueError):
        return None, "malformed"

    if img_w <= 0 or img_h <= 0 or width <= 0 or height <= 0:
        return None, "invalid_box"

    x_center = (x + (width / 2.0)) / img_w
    y_center = (y + (height / 2.0)) / img_h
    norm_w = width / img_w
    norm_h = height / img_h

    if not (
        0.0 <= x_center <= 1.0
        and 0.0 <= y_center <= 1.0
        and 0.0 < norm_w <= 1.0
        and 0.0 < norm_h <= 1.0
    ):
        return None, "invalid_box"

    return f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}", "ok"


def process_split_dtu(
    split: str,
    split_json: Path,
    dtu_images_root: Path,
    image_index: dict[str, Path],
    output_root: Path,
    crack_category_name: str,
) -> SplitStats:
    """Convert one DTU COCO split into prepared YOLO images and labels."""
    stats = SplitStats()

    raw = json.loads(split_json.read_text(encoding="utf-8"))
    images = raw.get("images", [])
    annotations = raw.get("annotations", [])
    categories = raw.get("categories", [])

    if (
        not isinstance(images, list)
        or not isinstance(annotations, list)
        or not isinstance(categories, list)
    ):
        raise ValueError(f"Unexpected COCO JSON structure in: {split_json}")

    crack_category_ids = select_crack_category_ids(categories, crack_category_name)
    if not crack_category_ids:
        raise RuntimeError(
            f"No crack category id found in {split_json} for '{crack_category_name}'."
        )

    image_meta: dict[int, dict] = {}
    for item in images:
        try:
            image_id = int(item.get("id"))
        except (TypeError, ValueError):
            stats.malformed_rows += 1
            continue
        image_meta[image_id] = item

    rows_by_image_id: dict[int, list[str]] = defaultdict(list)
    for annotation in annotations:
        try:
            category_id = int(annotation.get("category_id"))
            image_id = int(annotation.get("image_id"))
        except (TypeError, ValueError):
            stats.malformed_rows += 1
            continue

        if category_id not in crack_category_ids:
            stats.skipped_class_rows += 1
            continue

        meta = image_meta.get(image_id)
        if meta is None:
            stats.malformed_rows += 1
            continue

        label_row, status = coco_bbox_to_yolo(
            bbox=annotation.get("bbox", []),
            image_width=meta.get("width", 0),
            image_height=meta.get("height", 0),
        )
        if status == "ok" and label_row is not None:
            rows_by_image_id[image_id].append(label_row)
        elif status == "malformed":
            stats.malformed_rows += 1
        else:
            stats.invalid_box_rows += 1

    out_images_dir = output_root / "images" / split
    out_labels_dir = output_root / "labels" / split

    for image_id, meta in image_meta.items():
        file_name = str(meta.get("file_name", "")).strip()
        if not file_name:
            stats.malformed_rows += 1
            continue

        source_image = resolve_dtu_image_path(
            file_name=file_name,
            images_root=dtu_images_root,
            image_index=image_index,
        )
        relative = Path(file_name)
        out_image = out_images_dir / relative

        if source_image is not None:
            try:
                relative = source_image.relative_to(dtu_images_root)
                out_image = out_images_dir / relative
            except ValueError:
                relative = Path(Path(file_name).name)
                out_image = out_images_dir / relative
            out_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, out_image)
        else:
            generated = write_generated_patch_image(
                file_name=file_name,
                image_index=image_index,
                out_image=out_image,
            )
            if generated:
                stats.generated_patches += 1
            else:
                stats.missing_images += 1
                continue

        out_label = out_labels_dir / relative.with_suffix(".txt")
        out_label.parent.mkdir(parents=True, exist_ok=True)
        rows = rows_by_image_id.get(image_id, [])
        out_label.write_text(
            "\n".join(rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

        stats.images += 1
        stats.written_rows += len(rows)
        if rows:
            stats.positives += 1
        else:
            stats.negatives += 1

    return stats


def print_summary(
    output_root: Path,
    source_mode: str,
    source_root: Path,
    label_mode: str,
    split_stats: dict[str, SplitStats],
    cleaning_stats: CleaningStats | None = None,
    extra_info: dict[str, str] | None = None,
) -> None:
    """Print a compact summary of dataset preparation and optional cleaning."""
    print("Dataset preparation summary:")
    print(f"  source_mode: {source_mode}")
    print(f"  source_root: {source_root}")
    print(f"  output_root: {output_root}")
    print(f"  label_mode: {label_mode}")
    if extra_info:
        for key, value in extra_info.items():
            print(f"  {key}: {value}")
    if cleaning_stats is not None:
        print(
            f"  cleaning_label_rows_dropped_min_area: {cleaning_stats.label_rows_dropped_min_area}"
        )
        print(
            "  cleaning_label_rows_dropped_tiny_border: "
            f"{cleaning_stats.label_rows_dropped_tiny_border}"
        )
        print(
            "  cleaning_train_positive_images_dropped_low_std: "
            f"{cleaning_stats.train_positive_images_dropped_low_std}"
        )
        print(
            "  cleaning_train_negative_images_dropped_low_std: "
            f"{cleaning_stats.train_negative_images_dropped_low_std}"
        )
        print(
            "  cleaning_train_negative_images_dropped_ratio_cap: "
            f"{cleaning_stats.train_negative_images_dropped_ratio_cap}"
        )

    totals = SplitStats()

    for split in ("train", "val", "test"):
        stats = split_stats[split]
        totals.images += stats.images
        totals.positives += stats.positives
        totals.negatives += stats.negatives
        totals.generated_patches += stats.generated_patches
        totals.missing_images += stats.missing_images
        totals.missing_labels += stats.missing_labels
        totals.written_rows += stats.written_rows
        totals.malformed_rows += stats.malformed_rows
        totals.invalid_box_rows += stats.invalid_box_rows
        totals.skipped_class_rows += stats.skipped_class_rows

        print(f"\n[{split}]")
        print(f"  images: {stats.images}")
        print(f"  positives: {stats.positives}")
        print(f"  negatives: {stats.negatives}")
        print(f"  generated patch images: {stats.generated_patches}")
        print(f"  missing source images: {stats.missing_images}")
        print(f"  missing source labels: {stats.missing_labels}")
        print(f"  written annotations: {stats.written_rows}")
        print(f"  malformed rows skipped: {stats.malformed_rows}")
        print(f"  invalid box rows skipped: {stats.invalid_box_rows}")
        print(f"  out-of-scope class rows skipped: {stats.skipped_class_rows}")

    print("\n[total]")
    print(f"  images: {totals.images}")
    print(f"  positives: {totals.positives}")
    print(f"  negatives: {totals.negatives}")
    print(f"  generated patch images: {totals.generated_patches}")
    print(f"  missing source images: {totals.missing_images}")
    print(f"  missing source labels: {totals.missing_labels}")
    print(f"  written annotations: {totals.written_rows}")
    print(f"  malformed rows skipped: {totals.malformed_rows}")
    print(f"  invalid box rows skipped: {totals.invalid_box_rows}")
    print(f"  out-of-scope class rows skipped: {totals.skipped_class_rows}")


def main() -> int:
    """Prepare the requested dataset source and apply optional cleaning filters."""
    args = parse_args()
    validate_cleaning_args(args)

    output_root = args.output_root.resolve()
    split_stats: dict[str, SplitStats] = {}
    cleaning_stats = CleaningStats()
    source_root_for_summary: Path
    label_mode = args.class_mode
    extra_info: dict[str, str] = {}

    if args.source_mode == "flat_yolo":
        if args.source_root is None:
            raise ValueError("--source-root is required when --source-mode flat_yolo")

        validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

        source_root = args.source_root.resolve()
        source_images_dir = source_root / "images"
        source_labels_dir = source_root / "labels"

        if not source_root.exists():
            raise FileNotFoundError(f"Source root does not exist: {source_root}")
        if not source_labels_dir.exists():
            raise FileNotFoundError(f"Missing labels directory: {source_labels_dir}")

        image_paths = collect_images(source_images_dir)
        split_map = split_images(
            image_paths=image_paths,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

        reset_output_dirs(output_root)
        for split in ("train", "val", "test"):
            split_stats[split] = process_split_flat(
                split=split,
                split_images_list=split_map[split],
                source_images_dir=source_images_dir,
                source_labels_dir=source_labels_dir,
                output_root=output_root,
                class_mode=args.class_mode,
            )

        source_root_for_summary = source_root

    elif args.source_mode == "dtu_annotations":
        if args.dtu_root is not None:
            dtu_root_path = args.dtu_root.resolve()
        elif args.source_root is not None:
            dtu_root_path = args.source_root.resolve().parent / "DTU-annotations"
        else:
            dtu_root_path = (Path("datasets") / "DTU-annotations").resolve()

        dtu_root = ensure_dtu_repo(
            dtu_root=dtu_root_path,
            dtu_repo_url=args.dtu_repo_url,
            refresh=args.dtu_refresh,
        )
        if args.dtu_images_root is not None:
            dtu_images_root = args.dtu_images_root.resolve()
        else:
            dtu_images_root = resolve_default_dtu_images_root(
                source_root=args.source_root,
                dataset_id=args.dtu_dataset_id,
            )

        download_stats: DownloadStats | None = None
        if args.dtu_download_images:
            download_stats = download_dtu_images(
                dataset_id=args.dtu_dataset_id,
                images_root=dtu_images_root,
                timeout_seconds=args.dtu_timeout_seconds,
                workers=args.dtu_download_workers,
                overwrite_images=args.dtu_overwrite_images,
                max_download_files=args.dtu_max_download_files,
            )
            if download_stats.failed_files > 0:
                raise RuntimeError(
                    f"DTU image download failed for {download_stats.failed_files} file(s). "
                    "Retry with --dtu-download-workers 1 or rerun with --dtu-overwrite-images."
                )

        if not dtu_images_root.exists():
            raise FileNotFoundError(
                f"DTU images root does not exist: {dtu_images_root}. "
                "Enable download with --dtu-download-images or provide --dtu-images-root."
            )

        image_index, duplicate_names = build_image_name_index(dtu_images_root)
        split_json_map = resolve_dtu_json_paths(
            dtu_root=dtu_root,
            dtu_variant=args.dtu_variant,
        )

        reset_output_dirs(output_root)
        for split in ("train", "val", "test"):
            split_stats[split] = process_split_dtu(
                split=split,
                split_json=split_json_map[split],
                dtu_images_root=dtu_images_root,
                image_index=image_index,
                output_root=output_root,
                crack_category_name=args.dtu_crack_category,
            )

        source_root_for_summary = dtu_root
        label_mode = f"dtu_crack_only:{args.dtu_crack_category}"
        extra_info = {
            "dtu_dataset_id": args.dtu_dataset_id,
            "dtu_variant": args.dtu_variant,
            "dtu_images_root": str(dtu_images_root),
            "duplicate_image_names_ignored_in_index": str(duplicate_names),
        }
        if download_stats is not None:
            extra_info["dtu_download_total_files"] = str(download_stats.total_files)
            extra_info["dtu_download_downloaded_files"] = str(download_stats.downloaded_files)
            extra_info["dtu_download_skipped_existing_files"] = str(
                download_stats.skipped_existing_files
            )
            extra_info["dtu_download_failed_files"] = str(download_stats.failed_files)
    else:
        raise ValueError(f"Unsupported source mode: {args.source_mode}")

    cleaning_enabled = any(
        (
            args.min_box_area > 0,
            args.tiny_border_box_area > 0,
            args.min_train_positive_image_std is not None,
            args.min_train_negative_image_std is not None,
            args.max_train_negative_ratio is not None,
        )
    )
    if cleaning_enabled:
        cleaning_stats = apply_output_cleaning(
            output_root=output_root,
            seed=args.seed,
            min_box_area=args.min_box_area,
            tiny_border_box_area=args.tiny_border_box_area,
            border_margin=args.border_margin,
            min_train_positive_image_std=args.min_train_positive_image_std,
            min_train_negative_image_std=args.min_train_negative_image_std,
            max_train_negative_ratio=args.max_train_negative_ratio,
        )
        refresh_output_split_counts(output_root=output_root, split_stats=split_stats)
        extra_info.update(
            {
                "cleaning_enabled": "true",
                "cleaning_min_box_area": str(args.min_box_area),
                "cleaning_tiny_border_box_area": str(args.tiny_border_box_area),
                "cleaning_border_margin": str(args.border_margin),
                "cleaning_min_train_positive_image_std": str(args.min_train_positive_image_std),
                "cleaning_min_train_negative_image_std": str(args.min_train_negative_image_std),
                "cleaning_max_train_negative_ratio": str(args.max_train_negative_ratio),
            }
        )

    print_summary(
        output_root=output_root,
        source_mode=args.source_mode,
        source_root=source_root_for_summary,
        label_mode=label_mode,
        split_stats=split_stats,
        cleaning_stats=cleaning_stats if cleaning_enabled else None,
        extra_info=extra_info,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
