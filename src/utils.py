"""Shared utility helpers for dataset paths, YAML config, and metric extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def merge_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge CLI overrides into base config, skipping None values."""
    merged = dict(base)
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value
    return merged


def resolve_path(value: str | Path, base_dir: Path) -> Path:
    """Resolve path relative to base_dir unless absolute."""
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def resolve_data_root(data_cfg: dict[str, Any], data_cfg_path: Path) -> Path:
    """Resolve dataset root directory from data config."""
    root_value = data_cfg.get("path", ".")
    root_path = Path(root_value)
    if root_path.is_absolute():
        return root_path

    cfg_relative = (data_cfg_path.parent / root_path).resolve()
    repo_relative = (Path(__file__).resolve().parents[1] / root_path).resolve()

    if cfg_relative.exists():
        return cfg_relative
    if repo_relative.exists():
        return repo_relative

    # Default to repo-relative for starter configs like path: ./data in configs/data.yaml.
    return repo_relative


def resolve_split_dir(data_cfg: dict[str, Any], data_cfg_path: Path, split: str) -> Path | None:
    """Resolve train/val/test image directory from data config."""
    split_value = data_cfg.get(split)
    if split_value in (None, ""):
        return None

    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path

    data_root = resolve_data_root(data_cfg, data_cfg_path)
    return (data_root / split_path).resolve()


def infer_labels_dir(images_dir: Path) -> Path:
    """Infer labels directory from an images directory."""
    parts = list(images_dir.parts)
    indexes = [idx for idx, part in enumerate(parts) if part.lower() == "images"]

    if indexes:
        parts[indexes[-1]] = "labels"
        return Path(*parts)

    return images_dir.parent / "labels" / images_dir.name


def label_path_for_image(
    image_path: Path, images_dir: Path, labels_dir: Path | None = None
) -> Path:
    """Map one image path to expected label path under labels_dir."""
    labels_dir = labels_dir or infer_labels_dir(images_dir)
    relative = image_path.relative_to(images_dir)
    return labels_dir / relative.with_suffix(".txt")


def list_image_files(directory: Path | None) -> list[Path]:
    """List image files recursively in deterministic order."""
    if directory is None or not directory.exists():
        return []
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def normalize_names(names: Any) -> dict[int, str]:
    """Normalize YOLO names to integer-keyed dictionary."""
    if isinstance(names, list):
        return {idx: str(value) for idx, value in enumerate(names)}

    if isinstance(names, dict):
        normalized: dict[int, str] = {}
        for key, value in names.items():
            normalized[int(key)] = str(value)
        return dict(sorted(normalized.items()))

    return {}


def extract_detection_metrics(results_obj: Any) -> dict[str, float]:
    """Extract core detection metrics from Ultralytics results object."""
    results_dict = getattr(results_obj, "results_dict", None) or {}
    key_map = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)",
        "mAP50-95": "metrics/mAP50-95(B)",
    }

    metrics: dict[str, float] = {}
    for label, key in key_map.items():
        value = results_dict.get(key)
        if value is None:
            continue
        metrics[label] = float(value)

    return metrics


def default_best_model_path() -> Path:
    """Default baseline best model location."""
    return Path("runs/train/cracker_yolo26s_baseline/weights/best.pt")
