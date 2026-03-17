#!/usr/bin/env python3
"""Run batch inference with a trained YOLO crack detector."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import default_best_model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI options for prediction export."""
    parser = argparse.ArgumentParser(description="Run YOLO inference on images/folder.")
    parser.add_argument("--model", type=Path, default=default_best_model_path())
    parser.add_argument(
        "--source", type=str, required=True, help="Image path, directory, glob, video, or stream."
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/predict")
    parser.add_argument("--name", type=str, default="cracker_infer")
    parser.add_argument(
        "--save-txt", action="store_true", help="Save detections in YOLO txt format."
    )
    return parser.parse_args()


def main() -> int:
    """Execute prediction and save rendered detections to disk."""
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    print(f"Exact command: {shlex.join(['python', *sys.argv])}")

    model_path = args.model.resolve()
    project_path = Path(args.project).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print("Inference settings:")
    print(f"  model: {model_path}")
    print(f"  source: {args.source}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  conf: {args.conf}")
    print(f"  iou: {args.iou}")
    print(f"  device: {args.device}")
    print(f"  project/name: {project_path}/{args.name}")

    model = YOLO(str(model_path))
    predictions = model.predict(
        source=args.source,
        save=True,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=str(project_path),
        name=args.name,
        save_txt=args.save_txt,
        save_conf=True,
    )

    if predictions:
        save_dir = getattr(predictions[0], "save_dir", None)
        if save_dir is not None:
            print(f"Predictions saved to: {save_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
