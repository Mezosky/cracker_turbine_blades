#!/usr/bin/env python3
"""Export trained YOLO checkpoints into deployment formats."""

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
    """Parse CLI options for model export."""
    parser = argparse.ArgumentParser(description="Export trained YOLO model to deployment format.")
    parser.add_argument("--model", type=Path, default=default_best_model_path())
    parser.add_argument(
        "--format", type=str, default="onnx", help="Export format, e.g. onnx, torchscript, engine."
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Load a trained checkpoint and export it with Ultralytics."""
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    print(f"Exact command: {shlex.join(['python', *sys.argv])}")

    model_path = args.model.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print("Export settings:")
    print(f"  model: {model_path}")
    print(f"  format: {args.format}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  device: {args.device}")
    print(f"  half: {args.half}")
    print(f"  dynamic: {args.dynamic}")

    model = YOLO(str(model_path))
    exported_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        dynamic=args.dynamic,
    )

    print(f"Export completed: {exported_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
