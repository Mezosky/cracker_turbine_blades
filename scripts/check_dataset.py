#!/usr/bin/env python3
"""Audit YOLO datasets for structural issues and common crack-label noise patterns."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    infer_labels_dir,
    label_path_for_image,
    list_image_files,
    load_yaml,
    normalize_names,
    resolve_split_dir,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the dataset audit."""
    parser = argparse.ArgumentParser(description="Audit a YOLO detection dataset before training.")
    parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data.yaml",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 when warnings are found.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Max example file paths shown per issue category.",
    )
    parser.add_argument(
        "--tiny-box-area",
        type=float,
        default=0.001,
        help="Warn on valid YOLO boxes with normalized area below this threshold.",
    )
    parser.add_argument(
        "--tiny-border-box-area",
        type=float,
        default=0.001,
        help=(
            "Warn on valid YOLO boxes below this area when they also touch the image border "
            "within --border-margin."
        ),
    )
    parser.add_argument(
        "--border-margin",
        type=float,
        default=0.015,
        help="Border margin used for border-box heuristics.",
    )
    parser.add_argument(
        "--low-std-threshold",
        type=float,
        default=8.0,
        help="Warn on positive images whose grayscale std is below this threshold.",
    )
    parser.add_argument(
        "--skip-image-analysis",
        action="store_true",
        help="Skip grayscale std analysis for positive images.",
    )
    return parser.parse_args()


def parse_label_file(
    label_path: Path,
    num_classes: int,
    class_counts: Counter,
    tiny_box_area: float,
    tiny_border_box_area: float,
    border_margin: float,
) -> dict[str, Any]:
    """Parse one label file and collect structural plus heuristic issues."""
    issues: dict[str, Any] = {
        "empty_labels": [],
        "invalid_rows": [],
        "bad_class_ids": [],
        "out_of_range_boxes": [],
        "tiny_box_rows": [],
        "tiny_border_box_rows": [],
        "box_count": 0,
        "border_box_count": 0,
        "has_valid_boxes": False,
    }

    lines = [
        line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not lines:
        issues["empty_labels"].append(str(label_path))
        return issues

    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            issues["invalid_rows"].append(
                f"{label_path}:{line_no} -> expected 5 values, got {len(parts)}"
            )
            continue

        try:
            class_raw = float(parts[0])
            class_id = int(class_raw)
        except ValueError:
            issues["invalid_rows"].append(f"{label_path}:{line_no} -> class id is not numeric")
            continue

        if class_raw != class_id:
            issues["invalid_rows"].append(f"{label_path}:{line_no} -> class id must be integer")
            continue

        if class_id < 0 or class_id >= num_classes:
            issues["bad_class_ids"].append(
                f"{label_path}:{line_no} -> class_id={class_id} not in [0, {max(num_classes - 1, 0)}]"
            )
        else:
            class_counts[class_id] += 1

        try:
            xc, yc, w, h = [float(value) for value in parts[1:]]
        except ValueError:
            issues["invalid_rows"].append(f"{label_path}:{line_no} -> bbox values must be numeric")
            continue

        out_of_range = False
        for value_name, value in (("x", xc), ("y", yc), ("w", w), ("h", h)):
            if not 0.0 <= value <= 1.0:
                issues["out_of_range_boxes"].append(
                    f"{label_path}:{line_no} -> {value_name}={value} outside [0, 1]"
                )
                out_of_range = True
                break
        if out_of_range:
            continue

        issues["has_valid_boxes"] = True
        issues["box_count"] += 1

        area = w * h
        x1 = xc - (w / 2.0)
        y1 = yc - (h / 2.0)
        x2 = xc + (w / 2.0)
        y2 = yc + (h / 2.0)
        touches_border = (
            x1 < border_margin
            or y1 < border_margin
            or x2 > (1.0 - border_margin)
            or y2 > (1.0 - border_margin)
        )
        if touches_border:
            issues["border_box_count"] += 1

        if tiny_box_area > 0 and area < tiny_box_area:
            issues["tiny_box_rows"].append(f"{label_path}:{line_no} -> area={area:.6f}")

        if tiny_border_box_area > 0 and area < tiny_border_box_area and touches_border:
            issues["tiny_border_box_rows"].append(f"{label_path}:{line_no} -> area={area:.6f}")

    return issues


def grayscale_std(image_path: Path) -> float:
    """Compute grayscale standard deviation for one image."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for image-quality-aware dataset auditing.") from exc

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


def show_examples(title: str, values: list[str], max_examples: int) -> None:
    """Print a bounded sample of issue examples for one category."""
    print(f"\n{title}: {len(values)}")
    for entry in values[:max_examples]:
        print(f"  - {entry}")
    if len(values) > max_examples:
        print(f"  ... and {len(values) - max_examples} more")


def audit_split(
    split: str,
    images_dir: Path | None,
    num_classes: int,
    max_examples: int,
    tiny_box_area: float,
    tiny_border_box_area: float,
    border_margin: float,
    low_std_threshold: float,
    analyze_images: bool,
) -> dict[str, Any]:
    """Audit one dataset split and return structured counts and issue lists."""
    report: dict[str, Any] = {
        "split": split,
        "images": 0,
        "labels": 0,
        "positive_images": 0,
        "missing_labels": [],
        "orphan_labels": [],
        "empty_labels": [],
        "invalid_rows": [],
        "bad_class_ids": [],
        "out_of_range_boxes": [],
        "tiny_box_rows": [],
        "tiny_border_box_rows": [],
        "positive_low_std_images": [],
        "box_count": 0,
        "border_box_count": 0,
        "class_counts": Counter(),
        "errors": [],
    }

    print(f"\n=== Split: {split} ===")

    if images_dir is None:
        report["errors"].append(f"Split '{split}' is not defined in data config.")
        show_examples("Split errors", report["errors"], max_examples)
        return report

    if not images_dir.exists():
        report["errors"].append(f"Images directory does not exist: {images_dir}")
        show_examples("Split errors", report["errors"], max_examples)
        return report

    images = list_image_files(images_dir)
    report["images"] = len(images)

    labels_dir = infer_labels_dir(images_dir)
    label_files = sorted(labels_dir.rglob("*.txt")) if labels_dir.exists() else []
    report["labels"] = len(label_files)

    image_keys = {image.relative_to(images_dir).with_suffix("").as_posix() for image in images}

    for image in images:
        expected = label_path_for_image(image, images_dir, labels_dir)
        if not expected.exists():
            report["missing_labels"].append(str(expected))
            continue

        parsed = parse_label_file(
            expected,
            num_classes=num_classes,
            class_counts=report["class_counts"],
            tiny_box_area=tiny_box_area,
            tiny_border_box_area=tiny_border_box_area,
            border_margin=border_margin,
        )
        for key in (
            "empty_labels",
            "invalid_rows",
            "bad_class_ids",
            "out_of_range_boxes",
            "tiny_box_rows",
            "tiny_border_box_rows",
        ):
            report[key].extend(parsed[key])
        report["box_count"] += parsed["box_count"]
        report["border_box_count"] += parsed["border_box_count"]
        if parsed["has_valid_boxes"]:
            report["positive_images"] += 1
            if analyze_images:
                image_std = grayscale_std(image)
                if image_std < low_std_threshold:
                    report["positive_low_std_images"].append(
                        f"{image} -> std={image_std:.2f}, boxes={parsed['box_count']}"
                    )

    for label_path in label_files:
        key = label_path.relative_to(labels_dir).with_suffix("").as_posix()
        if key not in image_keys:
            report["orphan_labels"].append(str(label_path))

    print(f"Images: {report['images']}")
    print(f"Labels: {report['labels']}")
    print(f"Positive images: {report['positive_images']}")
    print(f"Negative images: {report['images'] - report['positive_images']}")
    print(f"Boxes: {report['box_count']}")
    if report["box_count"] > 0:
        tiny_box_fraction = len(report["tiny_box_rows"]) / report["box_count"]
        tiny_border_fraction = len(report["tiny_border_box_rows"]) / report["box_count"]
        border_fraction = report["border_box_count"] / report["box_count"]
        print(
            f"Tiny boxes (<{tiny_box_area}): {len(report['tiny_box_rows'])} ({tiny_box_fraction:.1%})"
        )
        print(f"Border-touching boxes: {report['border_box_count']} ({border_fraction:.1%})")
        print(
            f"Tiny border boxes (<{tiny_border_box_area}, margin={border_margin}): "
            f"{len(report['tiny_border_box_rows'])} ({tiny_border_fraction:.1%})"
        )

    show_examples("Missing label files", report["missing_labels"], max_examples)
    show_examples("Orphan label files", report["orphan_labels"], max_examples)
    show_examples("Empty label files", report["empty_labels"], max_examples)
    show_examples("Invalid label rows", report["invalid_rows"], max_examples)
    show_examples("Bad class ids", report["bad_class_ids"], max_examples)
    show_examples("Out-of-range boxes", report["out_of_range_boxes"], max_examples)
    show_examples("Tiny box rows", report["tiny_box_rows"], max_examples)
    show_examples("Tiny border box rows", report["tiny_border_box_rows"], max_examples)
    if analyze_images:
        show_examples(
            f"Low-std positive images (<{low_std_threshold})",
            report["positive_low_std_images"],
            max_examples,
        )

    return report


def main() -> int:
    """Run the dataset audit and print actionable findings."""
    args = parse_args()

    data_cfg_path = args.data_config.resolve()
    if not data_cfg_path.exists():
        raise FileNotFoundError(f"data config not found: {data_cfg_path}")

    data_cfg = load_yaml(data_cfg_path)
    names = normalize_names(data_cfg.get("names", {}))
    num_classes = len(names)

    if num_classes == 0:
        print(
            "[WARN] No classes found in data config names. Assuming 1 class for validation checks."
        )
        num_classes = 1

    print("Dataset audit settings:")
    print(f"  data_config: {data_cfg_path}")
    print(f"  classes: {names if names else '{0: class_0}'}")
    print(f"  tiny_box_area: {args.tiny_box_area}")
    print(f"  tiny_border_box_area: {args.tiny_border_box_area}")
    print(f"  border_margin: {args.border_margin}")
    print(f"  low_std_threshold: {args.low_std_threshold}")
    print(f"  analyze_images: {not args.skip_image_analysis}")

    split_reports = []
    for split in ("train", "val", "test"):
        images_dir = resolve_split_dir(data_cfg, data_cfg_path, split)
        split_reports.append(
            audit_split(
                split=split,
                images_dir=images_dir,
                num_classes=num_classes,
                max_examples=args.max_examples,
                tiny_box_area=args.tiny_box_area,
                tiny_border_box_area=args.tiny_border_box_area,
                border_margin=args.border_margin,
                low_std_threshold=args.low_std_threshold,
                analyze_images=not args.skip_image_analysis,
            )
        )

    global_class_counts = Counter()
    total_images = 0
    total_positive_images = 0
    total_box_count = 0
    total_tiny_boxes = 0
    total_tiny_border_boxes = 0
    total_low_std_positives = 0
    for report in split_reports:
        global_class_counts.update(report["class_counts"])
        total_images += report["images"]
        total_positive_images += report["positive_images"]
        total_box_count += report["box_count"]
        total_tiny_boxes += len(report["tiny_box_rows"])
        total_tiny_border_boxes += len(report["tiny_border_box_rows"])
        total_low_std_positives += len(report["positive_low_std_images"])

    print("\n=== Dataset Summary ===")
    print(f"Class counts: {dict(sorted(global_class_counts.items()))}")
    print(f"Images: {total_images}")
    print(f"Positive images: {total_positive_images}")
    print(f"Negative images: {total_images - total_positive_images}")
    print(f"Boxes: {total_box_count}")
    if total_box_count > 0:
        print(f"Tiny-box fraction: {total_tiny_boxes / total_box_count:.1%}")
        print(f"Tiny-border-box fraction: {total_tiny_border_boxes / total_box_count:.1%}")
    if total_positive_images > 0:
        print(f"Positive-image rate: {total_positive_images / total_images:.1%}")
    if not args.skip_image_analysis:
        print(f"Low-std positive images: {total_low_std_positives}")

    nonzero = [count for count in global_class_counts.values() if count > 0]
    if len(nonzero) >= 2:
        imbalance_ratio = max(nonzero) / max(min(nonzero), 1)
        print(f"Class imbalance ratio (max/min non-zero): {imbalance_ratio:.2f}")
    else:
        imbalance_ratio = 1.0
        print("Class imbalance ratio: n/a (single active class)")

    warnings = 0
    critical = 0

    for report in split_reports:
        warnings += len(report["missing_labels"])
        warnings += len(report["orphan_labels"])
        warnings += len(report["empty_labels"])
        warnings += len(report["invalid_rows"])
        warnings += len(report["bad_class_ids"])
        warnings += len(report["out_of_range_boxes"])
        warnings += len(report["tiny_box_rows"])
        warnings += len(report["tiny_border_box_rows"])
        warnings += len(report["positive_low_std_images"])

        if report["split"] in {"train", "val"} and report["images"] == 0:
            critical += 1
        if report["errors"]:
            critical += len(report["errors"])

    print("\n=== Suggested Fixes ===")
    if warnings == 0 and critical == 0:
        print("- Dataset looks healthy for a baseline run.")
    else:
        print("- Ensure every image has a matching label file (empty file for true negatives).")
        print("- Remove or relink orphan labels that do not map to any image file.")
        print("- Fix malformed rows to: <class_id> <x_center> <y_center> <width> <height>.")
        print("- Keep class ids inside configured `names` range.")
        print("- Keep bbox values normalized to [0, 1].")
        if (
            total_positive_images > 0
            and (total_images - total_positive_images) / total_positive_images > 2.0
        ):
            print(
                "- Train split is negative-heavy; consider capping train negatives with --max-train-negative-ratio."
            )
        if total_tiny_border_boxes > 0:
            print(
                "- Many tiny border boxes look like patch fragments; consider "
                "--tiny-border-box-area 0.001 --border-margin 0.015 in prepare_dataset.py."
            )
        if total_low_std_positives > 0:
            print(
                "- Some positive tiles are nearly textureless; review those labels or "
                "drop train positives below a grayscale std threshold."
            )
        if imbalance_ratio > 10.0:
            print("- Dataset is highly imbalanced; add samples or use oversampling/augmentations.")

    if critical > 0:
        print("\nAudit result: FAILED (critical issues)")
        return 2

    if args.strict and warnings > 0:
        print("\nAudit result: FAILED (strict mode with warnings)")
        return 1

    print("\nAudit result: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
