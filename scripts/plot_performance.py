#!/usr/bin/env python3
"""Build plots and compact reports from an Ultralytics training run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for report generation."""
    parser = argparse.ArgumentParser(
        description="Plot training performance and build prediction example grids."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing results.csv",
    )
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=None,
        help="Directory with prediction images (optional)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <run-dir>/analysis)",
    )
    parser.add_argument("--max-example-images", type=int, default=16)
    parser.add_argument("--grid-cell-width", type=int, default=480)
    parser.add_argument("--grid-cell-height", type=int, default=320)
    return parser.parse_args()


def to_float(value: str | None) -> float | None:
    """Convert CSV text into a finite float when possible."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def read_results_csv(results_csv: Path) -> tuple[list[dict[str, float | None]], list[str]]:
    """Load Ultralytics ``results.csv`` into normalized numeric rows."""
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError(f"results.csv has no headers: {results_csv}")

        headers = [header.strip() for header in reader.fieldnames]
        rows: list[dict[str, float | None]] = []

        for raw_row in reader:
            normalized: dict[str, float | None] = {}
            for raw_key, raw_value in raw_row.items():
                key = raw_key.strip()
                normalized[key] = to_float(raw_value)
            rows.append(normalized)

    if not rows:
        raise RuntimeError(f"results.csv is empty: {results_csv}")

    return rows, headers


def extract_series(rows: list[dict[str, float | None]], key: str) -> tuple[list[int], list[float]]:
    """Extract one metric series and its epoch axis from parsed results rows."""
    epochs: list[int] = []
    values: list[float] = []

    for idx, row in enumerate(rows):
        value = row.get(key)
        if value is None:
            continue

        epoch_val = row.get("epoch")
        if epoch_val is None:
            epoch = idx
        else:
            epoch = int(round(epoch_val))

        epochs.append(epoch)
        values.append(value)

    return epochs, values


def plot_group(
    rows: list[dict[str, float | None]],
    keys: list[str],
    title: str,
    y_label: str,
    out_path: Path,
) -> bool:
    """Plot a group of related metrics to a single image."""
    if not keys:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False

    for key in keys:
        x, y = extract_series(rows, key)
        if not y:
            continue
        ax.plot(x, y, linewidth=2, label=key)
        plotted = True

    if not plotted:
        plt.close(fig)
        return False

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def build_summary(rows: list[dict[str, float | None]], headers: list[str]) -> dict[str, object]:
    """Summarize final and best validation metrics from the training log."""
    final_row = rows[-1]

    selected_keys = [
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]

    final_metrics: dict[str, float] = {}
    for key in selected_keys:
        if key in final_row and final_row[key] is not None:
            final_metrics[key] = float(final_row[key])

    best_metrics: dict[str, dict[str, float | int]] = {}
    for metric_key in (
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ):
        if metric_key not in headers:
            continue

        best_value = None
        best_epoch = None
        for idx, row in enumerate(rows):
            value = row.get(metric_key)
            if value is None:
                continue
            epoch_val = row.get("epoch")
            epoch = int(round(epoch_val)) if epoch_val is not None else idx

            if best_value is None or value > best_value:
                best_value = value
                best_epoch = epoch

        if best_value is not None and best_epoch is not None:
            best_metrics[metric_key] = {
                "value": float(best_value),
                "epoch": int(best_epoch),
            }

    return {
        "epochs_logged": len(rows),
        "final": final_metrics,
        "best": best_metrics,
    }


def write_summary_csv(summary: dict[str, object], out_csv: Path) -> None:
    """Write the compact JSON summary into a flat CSV file."""
    rows: list[tuple[str, str]] = []

    final = summary.get("final", {})
    if isinstance(final, dict):
        for key, value in final.items():
            rows.append((f"final::{key}", f"{float(value):.6f}"))

    best = summary.get("best", {})
    if isinstance(best, dict):
        for key, payload in best.items():
            if isinstance(payload, dict):
                val = payload.get("value")
                epoch = payload.get("epoch")
                if val is not None:
                    rows.append((f"best::{key}::value", f"{float(val):.6f}"))
                if epoch is not None:
                    rows.append((f"best::{key}::epoch", str(int(epoch))))

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for metric, value in rows:
            writer.writerow([metric, value])


def discover_pred_dir(run_dir: Path) -> Path | None:
    """Infer the default validation prediction directory for a run."""
    candidate = run_dir.parents[1] / "val" / "cracker_val_examples"
    return candidate if candidate.exists() else None


def collect_prediction_images(pred_dir: Path) -> list[Path]:
    """Collect prediction images that can be used in the visual report grid."""
    return sorted(
        path
        for path in pred_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def make_grid_image(
    image_paths: list[Path],
    out_path: Path,
    cell_width: int,
    cell_height: int,
) -> None:
    """Assemble prediction example images into a labeled collage."""
    n_images = len(image_paths)
    cols = max(1, int(math.ceil(math.sqrt(n_images))))
    rows = int(math.ceil(n_images / cols))

    canvas = Image.new("RGB", (cols * cell_width, rows * cell_height), color=(24, 24, 24))
    drawer = ImageDraw.Draw(canvas)

    for idx, image_path in enumerate(image_paths):
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((cell_width - 12, cell_height - 30))

            col = idx % cols
            row = idx // cols
            x0 = col * cell_width
            y0 = row * cell_height

            x = x0 + (cell_width - rgb.width) // 2
            y = y0 + (cell_height - rgb.height - 18) // 2
            canvas.paste(rgb, (x, y))
            drawer.text((x0 + 6, y0 + cell_height - 18), image_path.name[:60], fill=(220, 220, 220))

    canvas.save(out_path, quality=95)


def main() -> int:
    """Generate plots, summaries, and optional prediction collages for one run."""
    args = parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(f"results.csv not found in run dir: {results_csv}")

    out_dir = args.out_dir.resolve() if args.out_dir else (run_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, headers = read_results_csv(results_csv)

    loss_keys = [key for key in headers if "loss" in key.lower()]
    metric_keys = [
        key
        for key in headers
        if key.startswith("metrics/")
        and any(term in key for term in ("precision", "recall", "mAP"))
    ]
    lr_keys = [key for key in headers if key.lower().startswith("lr/")]

    saved_plots: list[Path] = []

    if plot_group(rows, loss_keys, "Training and Validation Losses", "Loss", out_dir / "loss_curves.png"):
        saved_plots.append(out_dir / "loss_curves.png")

    if plot_group(
        rows,
        metric_keys,
        "Detection Metrics over Epochs",
        "Metric Value",
        out_dir / "metrics_curves.png",
    ):
        saved_plots.append(out_dir / "metrics_curves.png")

    if plot_group(rows, lr_keys, "Learning Rate Schedule", "Learning Rate", out_dir / "lr_curves.png"):
        saved_plots.append(out_dir / "lr_curves.png")

    summary = build_summary(rows, headers)
    summary["run_dir"] = str(run_dir)

    summary_json = out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_csv = out_dir / "summary.csv"
    write_summary_csv(summary, summary_csv)

    pred_dir = args.pred_dir.resolve() if args.pred_dir else discover_pred_dir(run_dir)
    grid_path = None

    if pred_dir and pred_dir.exists():
        pred_images = collect_prediction_images(pred_dir)
        if pred_images:
            chosen = pred_images[: max(args.max_example_images, 1)]
            grid_path = out_dir / "val_examples_grid.jpg"
            make_grid_image(
                image_paths=chosen,
                out_path=grid_path,
                cell_width=max(args.grid_cell_width, 120),
                cell_height=max(args.grid_cell_height, 120),
            )

    print("Performance report generated:")
    print(f"  run_dir: {run_dir}")
    print(f"  out_dir: {out_dir}")
    print(f"  summary_json: {summary_json}")
    print(f"  summary_csv: {summary_csv}")

    if saved_plots:
        print("  plots:")
        for plot_file in saved_plots:
            print(f"    - {plot_file}")
    else:
        print("  plots: none (no plottable metrics found)")

    if grid_path:
        print(f"  examples_grid: {grid_path}")
    else:
        print("  examples_grid: not generated (prediction directory missing or empty)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
