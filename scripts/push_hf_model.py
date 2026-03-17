#!/usr/bin/env python3
"""Stage and upload trained model artifacts to a Hugging Face model repo."""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import default_best_model_path


def parse_args() -> argparse.Namespace:
    """Parse CLI options for model repository uploads."""
    parser = argparse.ArgumentParser(description="Push trained model artifacts to a Hugging Face model repository.")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. your-username/cracker-yolo26m.")
    parser.add_argument("--model-path", type=Path, default=default_best_model_path())
    parser.add_argument("--onnx-path", type=Path, default=None, help="Optional ONNX file to upload.")
    parser.add_argument("--include-last", action="store_true", help="Also upload weights/last.pt when available.")
    parser.add_argument(
        "--no-run-artifacts",
        action="store_true",
        help="Skip run artifacts (results.csv, curves, args.yaml).",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private if it does not exist.")
    parser.add_argument(
        "--token",
        type=str,
        default=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        help="HF token. If omitted, uses local huggingface-cli auth.",
    )
    parser.add_argument("--commit-message", type=str, default="Upload crack detection model artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Prepare and list files without uploading.")
    return parser.parse_args()


def read_final_metrics(results_csv: Path) -> dict[str, float]:
    """Read the last logged validation metrics from ``results.csv`` when available."""
    if not results_csv.exists():
        return {}

    with results_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return {}

    last = rows[-1]
    key_map = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)",
        "mAP50-95": "metrics/mAP50-95(B)",
    }
    metrics: dict[str, float] = {}
    for label, key in key_map.items():
        raw = last.get(key)
        if raw is None:
            continue
        try:
            metrics[label] = float(raw)
        except ValueError:
            continue
    return metrics


def detect_run_dir(model_path: Path) -> Path | None:
    """Infer the parent training run directory from a checkpoint path."""
    if model_path.parent.name == "weights":
        return model_path.parent.parent
    return model_path.parent if model_path.parent.exists() else None


def gather_run_artifacts(run_dir: Path) -> list[tuple[Path, Path]]:
    """Collect standard training artifacts to stage alongside the checkpoint."""
    mappings: list[tuple[Path, Path]] = []
    for filename in (
        "args.yaml",
        "results.csv",
        "results.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "BoxF1_curve.png",
        "BoxPR_curve.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
    ):
        source = run_dir / filename
        if source.exists():
            mappings.append((source, Path("artifacts") / filename))

    analysis_dir = run_dir / "analysis"
    if analysis_dir.exists() and analysis_dir.is_dir():
        for source in sorted(analysis_dir.rglob("*")):
            if source.is_file():
                relative = source.relative_to(run_dir)
                mappings.append((source, Path("artifacts") / relative))
    return mappings


def write_model_card(
    destination: Path,
    repo_id: str,
    model_filename: str,
    run_dir: Path | None,
    metrics: dict[str, float],
) -> None:
    """Generate a lightweight README for the uploaded Hugging Face model repo."""
    run_label = None
    if run_dir is not None:
        try:
            run_label = str(run_dir.resolve().relative_to(ROOT))
        except ValueError:
            run_label = run_dir.name

    lines = [
        "# Crack Detection YOLO26 Model",
        "",
        f"This repository stores trained crack-detection weights for `{repo_id}`.",
        "",
        "## Files",
        f"- `{model_filename}`",
        "- `artifacts/` contains training curves and metadata (if available).",
        "",
    ]

    if run_label is not None:
        lines.append("## Training Run")
        lines.append(f"- Source run directory: `{run_label}`")
        lines.append("")

    if metrics:
        lines.extend(
            [
                "## Final Validation Metrics",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Precision | {metrics.get('precision', float('nan')):.4f} |",
                f"| Recall | {metrics.get('recall', float('nan')):.4f} |",
                f"| mAP50 | {metrics.get('mAP50', float('nan')):.4f} |",
                f"| mAP50-95 | {metrics.get('mAP50-95', float('nan')):.4f} |",
                "",
            ]
        )

    lines.extend(
        [
            "## Usage",
            "```python",
            "from ultralytics import YOLO",
            f"model = YOLO('{model_filename}')",
            "results = model.predict(source='image.jpg', conf=0.25)",
            "```",
            "",
        ]
    )

    destination.write_text("\n".join(lines), encoding="utf-8")


def copy_mappings(stage_dir: Path, mappings: list[tuple[Path, Path]]) -> list[Path]:
    """Copy staged files into a temporary upload directory."""
    staged_paths: list[Path] = []
    for source, relative in mappings:
        target = stage_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        staged_paths.append(target)
    return staged_paths


def print_staged_files(stage_dir: Path) -> None:
    """Print the files staged for upload or dry-run inspection."""
    print("Staged files:")
    for path in sorted(stage_dir.rglob("*")):
        if path.is_file():
            print(f"  - {path.relative_to(stage_dir)}")


def main() -> int:
    """Stage artifacts locally and optionally upload them to Hugging Face."""
    args = parse_args()
    print(f"Exact command: {shlex.join(['python', *sys.argv])}")

    model_path = args.model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    onnx_path = args.onnx_path.resolve() if args.onnx_path is not None else None
    if onnx_path is not None and not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    run_dir = detect_run_dir(model_path)
    include_run_artifacts = not args.no_run_artifacts

    print("HF model push settings:")
    print(f"  repo_id: {args.repo_id}")
    print(f"  model_path: {model_path}")
    print(f"  include_last: {args.include_last}")
    print(f"  include_run_artifacts: {include_run_artifacts}")
    print(f"  dry_run: {args.dry_run}")

    with tempfile.TemporaryDirectory(prefix="hf_model_stage_") as tmpdir:
        stage_dir = Path(tmpdir)

        mappings: list[tuple[Path, Path]] = [(model_path, Path(model_path.name))]

        if args.include_last:
            candidate = model_path.parent / "last.pt"
            if candidate.exists():
                mappings.append((candidate, Path("weights") / "last.pt"))

        if onnx_path is not None:
            mappings.append((onnx_path, Path(onnx_path.name)))

        if include_run_artifacts and run_dir is not None and run_dir.exists():
            mappings.extend(gather_run_artifacts(run_dir))

        copy_mappings(stage_dir, mappings)

        results_csv = stage_dir / "artifacts" / "results.csv"
        metrics = read_final_metrics(results_csv)
        write_model_card(
            destination=stage_dir / "README.md",
            repo_id=args.repo_id,
            model_filename=model_path.name,
            run_dir=run_dir,
            metrics=metrics,
        )

        print_staged_files(stage_dir)

        if args.dry_run:
            print("Dry run complete. No files were uploaded.")
            return 0

        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required. Install dependencies with: pip install -r requirements.txt"
            ) from exc

        if args.token is None:
            print("No token provided. Using local huggingface-cli auth if available.")

        api = HfApi(token=args.token)
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
            token=args.token,
        )
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=args.commit_message,
            token=args.token,
        )

    print(f"Model push complete: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
