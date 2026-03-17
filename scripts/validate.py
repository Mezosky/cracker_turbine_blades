#!/usr/bin/env python3
"""Validate a trained detector and export example predictions."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    default_best_model_path,
    extract_detection_metrics,
    list_image_files,
    load_yaml,
    resolve_split_dir,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for validation and prediction export."""
    parser = argparse.ArgumentParser(
        description="Validate a trained YOLO model and save sample predictions."
    )
    parser.add_argument("--model", type=Path, default=default_best_model_path())
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/val")
    parser.add_argument("--name", type=str, default="cracker_val")
    parser.add_argument("--pred-project", type=str, default="runs/val")
    parser.add_argument("--pred-name", type=str, default="cracker_val_examples")
    parser.add_argument("--max-pred-images", type=int, default=50)
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    """Run validation, summarize metrics, and save example validation predictions."""
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    print(f"Exact command: {shlex.join(['python', *sys.argv])}")

    model_path = args.model.resolve()
    data_cfg_path = args.data_config.resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not data_cfg_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_cfg_path}")

    data_cfg = load_yaml(data_cfg_path)
    project_path = Path(args.project).resolve()
    pred_project_path = Path(args.pred_project).resolve()

    print("Validation settings:")
    print(f"  model: {model_path}")
    print(f"  data: {data_cfg_path}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  batch: {args.batch}")
    print(f"  device: {args.device}")
    print(f"  project/name: {project_path}/{args.name}")

    model = YOLO(str(model_path))
    val_results = model.val(
        data=str(data_cfg_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_path),
        name=args.name,
        plots=True,
    )

    metrics = extract_detection_metrics(val_results)
    print("\nValidation summary:")
    if metrics:
        for key in ("precision", "recall", "mAP50", "mAP50-95"):
            value = metrics.get(key)
            if value is not None:
                print(f"  {key}: {value:.4f}")
    else:
        print("  Metrics unavailable from results object.")

    val_images_dir = resolve_split_dir(data_cfg, data_cfg_path, "val")
    example_images = list_image_files(val_images_dir)[: max(args.max_pred_images, 1)]

    if example_images:
        print(f"\nSaving prediction examples for {len(example_images)} validation images...")
        predictions = model.predict(
            source=[str(path) for path in example_images],
            save=True,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            project=str(pred_project_path),
            name=args.pred_name,
        )

        if predictions:
            save_dir = getattr(predictions[0], "save_dir", None)
            if save_dir is not None:
                print(f"Prediction examples saved to: {save_dir}")
    else:
        print("\nNo validation images found for example prediction export.")

    print("\nCommon error categories to inspect manually:")
    print("- False negatives on small or low-contrast crackers")
    print("- False positives on texture patterns or background clutter")
    print("- Duplicate boxes on one object")
    print("- Localization drift (box too loose/tight)")
    print("- Border/occlusion failures near image edges")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
