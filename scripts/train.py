#!/usr/bin/env python3
"""Train a YOLO crack detector with reproducible CLI overrides and W&B support."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    extract_detection_metrics,
    list_image_files,
    load_yaml,
    merge_overrides,
    resolve_split_dir,
)

MODEL_SIZE_TO_CHECKPOINT = {
    "n": "yolo26n.pt",
    "s": "yolo26s.pt",
    "m": "yolo26m.pt",
    "l": "yolo26l.pt",
    "x": "yolo26x.pt",
}

MANAGED_TRAIN_KEYS = {
    "model",
    "imgsz",
    "epochs",
    "patience",
    "batch",
    "device",
    "workers",
    "save_period",
    "resume",
    "cache",
    "pretrained",
    "project",
    "name",
    "wandb",
    "wandb_project",
    "wandb_entity",
    "wandb_mode",
    "wandb_tags",
    "wandb_notes",
}


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for training, caching, checkpointing, and W&B."""
    parser = argparse.ArgumentParser(description="Train YOLO baseline with configurable overrides.")
    parser.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))

    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--model-size",
        type=str,
        default=None,
        choices=tuple(MODEL_SIZE_TO_CHECKPOINT.keys()),
        help="YOLO26 size alias (n, s, m, l, x). Ignored if --model is provided.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="Resume training from latest checkpoint in project/name (or from --resume-from).",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a specific checkpoint to resume from (typically runs/.../weights/last.pt).",
    )
    parser.add_argument(
        "--save-period",
        type=int,
        default=None,
        help="Save a training checkpoint every N epochs (-1 disables periodic checkpoints).",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        choices=("auto", "ram", "disk", "false"),
        help="Image caching mode for Ultralytics dataloaders.",
    )
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument(
        "--wandb",
        dest="wandb",
        action="store_true",
        help="Enable Weights & Biases experiment tracking.",
    )
    wandb_group.add_argument(
        "--no-wandb",
        dest="wandb",
        action="store_false",
        help="Disable Weights & Biases experiment tracking.",
    )
    parser.set_defaults(wandb=None)
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Weights & Biases entity/team (optional).",
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=None,
        choices=("online", "offline", "disabled"),
        help="Weights & Biases mode.",
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        default=None,
        help="Comma-separated Weights & Biases tags.",
    )
    parser.add_argument(
        "--wandb-notes",
        type=str,
        default=None,
        help="Weights & Biases notes attached to the run.",
    )

    return parser.parse_args()


def print_settings(settings: dict[str, Any]) -> None:
    """Print the resolved training settings before launching Ultralytics."""
    print("Training settings:")
    for key in (
        "model",
        "data",
        "imgsz",
        "epochs",
        "patience",
        "batch",
        "device",
        "workers",
        "save_period",
        "resume",
        "cache",
        "wandb",
        "wandb_project",
        "wandb_mode",
        "pretrained",
        "project",
        "name",
    ):
        print(f"  {key}: {settings.get(key)}")

    extra_train_args = settings.get("extra_train_args")
    if isinstance(extra_train_args, dict) and extra_train_args:
        print("  extra_train_args:")
        for key in sorted(extra_train_args):
            print(f"    {key}: {extra_train_args[key]}")


def dataset_preflight(data_cfg_path: Path) -> None:
    """Verify required dataset splits exist before training starts."""
    data_cfg = load_yaml(data_cfg_path)
    split_counts: dict[str, int] = {}
    issues: list[str] = []

    for split in ("train", "val"):
        split_dir = resolve_split_dir(data_cfg, data_cfg_path, split)
        if split_dir is None:
            issues.append(f"- Split '{split}' is not defined in {data_cfg_path}.")
            continue
        if not split_dir.exists():
            issues.append(f"- Split '{split}' directory does not exist: {split_dir}")
            continue

        count = len(list_image_files(split_dir))
        split_counts[split] = count
        if count == 0:
            issues.append(f"- Split '{split}' has zero image files: {split_dir}")

    test_dir = resolve_split_dir(data_cfg, data_cfg_path, "test")
    if test_dir is not None and test_dir.exists():
        split_counts["test"] = len(list_image_files(test_dir))

    print("Dataset preflight:")
    for split in ("train", "val", "test"):
        if split in split_counts:
            print(f"  {split} images: {split_counts[split]}")

    if issues:
        joined_issues = "\n".join(issues)
        raise FileNotFoundError(
            "Dataset preflight failed before training:\n"
            f"{joined_issues}\n"
            "Fix dataset splits first, e.g. run:\n"
            "  python scripts/prepare_dataset.py --source-root /path/to/source --output-root data\n"
            "  python scripts/check_dataset.py --data-config configs/data.yaml --strict"
        )


def available_memory_bytes() -> int | None:
    """Estimate available system memory in bytes on Linux-like hosts."""
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024

    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else None
    avail_pages = os.sysconf("SC_AVPHYS_PAGES") if hasattr(os, "sysconf") else None
    if isinstance(page_size, int) and isinstance(avail_pages, int):
        return page_size * avail_pages
    return None


def estimate_split_bytes(data_cfg_path: Path, splits: tuple[str, ...] = ("train", "val")) -> int:
    """Estimate compressed image bytes for selected dataset splits."""
    data_cfg = load_yaml(data_cfg_path)
    total_bytes = 0
    for split in splits:
        split_dir = resolve_split_dir(data_cfg, data_cfg_path, split)
        if split_dir is None or not split_dir.exists():
            continue
        for image_path in list_image_files(split_dir):
            try:
                total_bytes += image_path.stat().st_size
            except OSError:
                continue
    return total_bytes


def resolve_cache_mode(cache_value: Any, data_cfg_path: Path) -> tuple[bool | str, str]:
    """Resolve Ultralytics cache mode from CLI/config inputs and host memory."""
    if cache_value is None:
        cache_value = "auto"

    if isinstance(cache_value, bool):
        return ("ram" if cache_value else False), f"cache resolved from bool: {cache_value}"

    normalized = str(cache_value).strip().lower()
    if normalized in {"false", "none", "off", "0", "no"}:
        return False, "cache disabled"
    if normalized in {"ram", "disk"}:
        return normalized, f"cache forced: {normalized}"
    if normalized not in {"auto", "true"}:
        return "disk", f"unknown cache '{cache_value}', falling back to disk"

    dataset_bytes = estimate_split_bytes(data_cfg_path=data_cfg_path, splits=("train", "val"))
    mem_bytes = available_memory_bytes()
    if dataset_bytes <= 0 or mem_bytes is None:
        return "disk", "auto cache fallback: unable to estimate dataset or memory"

    # RAM cache stores decoded arrays, typically much larger than compressed files.
    estimated_ram_need = int(dataset_bytes * 8.0)
    threshold = int(mem_bytes * 0.70)
    if estimated_ram_need <= threshold:
        return (
            "ram",
            "auto cache selected ram "
            f"(dataset~{dataset_bytes / (1024**3):.2f}GiB, est_ram~{estimated_ram_need / (1024**3):.2f}GiB, "
            f"available~{mem_bytes / (1024**3):.2f}GiB)",
        )

    return (
        "disk",
        "auto cache selected disk "
        f"(dataset~{dataset_bytes / (1024**3):.2f}GiB, est_ram~{estimated_ram_need / (1024**3):.2f}GiB, "
        f"available~{mem_bytes / (1024**3):.2f}GiB)",
    )


def parse_wandb_tags(value: Any) -> list[str]:
    """Normalize W&B tag inputs from comma-separated strings or lists."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(tag).strip() for tag in value if str(tag).strip()]
    return [tag.strip() for tag in str(value).split(",") if tag.strip()]


def resolve_extra_train_kwargs(merged: dict[str, Any]) -> dict[str, Any]:
    """Extract Ultralytics train kwargs that are not explicitly managed by this wrapper."""
    return {
        key: value
        for key, value in merged.items()
        if key not in MANAGED_TRAIN_KEYS and value is not None
    }


def to_float(value: Any) -> float | None:
    """Best-effort numeric conversion for logged metrics."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sanitize_metric_key(key: str) -> str:
    """Convert arbitrary metric keys into W&B-safe flat names."""
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", key.strip())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "metric"


def init_wandb_run(settings: dict[str, Any], data_cfg_path: Path, exact_command: str) -> Any:
    """Initialize a W&B run when experiment tracking is enabled."""
    if not bool(settings.get("wandb", False)):
        print("W&B: disabled")
        return None

    mode = str(settings.get("wandb_mode", "online")).strip().lower()
    if mode == "disabled":
        print("W&B: disabled by mode='disabled'")
        return None

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "Weights & Biases logging was requested, but `wandb` is not installed.\n"
            "Install with: pip install -r requirements.txt"
        ) from exc

    wandb_project = str(settings.get("wandb_project") or "cracker_detection")
    init_kwargs: dict[str, Any] = {
        "project": wandb_project,
        "name": str(settings.get("name")),
        "mode": mode,
        "job_type": "train",
        "config": {
            "model": settings.get("model"),
            "imgsz": settings.get("imgsz"),
            "epochs": settings.get("epochs"),
            "patience": settings.get("patience"),
            "batch": settings.get("batch"),
            "device": settings.get("device"),
            "workers": settings.get("workers"),
            "save_period": settings.get("save_period"),
            "cache": settings.get("cache"),
            "pretrained": settings.get("pretrained"),
            "project_dir": settings.get("project"),
            "run_name": settings.get("name"),
            "data_config": str(data_cfg_path),
        },
    }

    wandb_entity = settings.get("wandb_entity")
    if wandb_entity:
        init_kwargs["entity"] = str(wandb_entity)

    tags = parse_wandb_tags(settings.get("wandb_tags"))
    if tags:
        init_kwargs["tags"] = tags

    notes = settings.get("wandb_notes")
    if notes:
        init_kwargs["notes"] = str(notes)

    run = wandb.init(**init_kwargs)
    run.summary["exact_command"] = exact_command
    print(f"W&B: enabled (project={wandb_project}, mode={mode}, run={run.name})")
    return run


def log_wandb_metrics_from_csv(run: Any, results_csv: Path) -> None:
    """Replay epoch metrics from ``results.csv`` into W&B when needed."""
    if not results_csv.exists():
        return

    with results_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            epoch_value = to_float(row.get("epoch"))
            step = int(epoch_value) if epoch_value is not None else None
            payload: dict[str, float] = {}
            for key, value in row.items():
                if key in {"epoch", None, ""}:
                    continue
                numeric = to_float(value)
                if numeric is None:
                    continue
                payload[f"epoch_metrics/{sanitize_metric_key(key)}"] = numeric
            if payload:
                if step is None:
                    run.log(payload)
                else:
                    run.log(payload, step=step)


def log_wandb_artifacts_and_plots(
    run: Any,
    run_dir: Path,
    val_dir: Path | None,
    summary_metrics: dict[str, float],
    log_epoch_metrics_from_csv: bool = True,
) -> None:
    """Upload plots, validation previews, checkpoints, and summary metrics to W&B."""
    import wandb

    for key, value in summary_metrics.items():
        run.summary[f"final/{key}"] = float(value)

    results_csv = run_dir / "results.csv"
    if log_epoch_metrics_from_csv:
        log_wandb_metrics_from_csv(run, results_csv)

    plot_candidates = [
        run_dir / "results.png",
        run_dir / "BoxP_curve.png",
        run_dir / "BoxR_curve.png",
        run_dir / "BoxF1_curve.png",
        run_dir / "BoxPR_curve.png",
        run_dir / "confusion_matrix.png",
        run_dir / "confusion_matrix_normalized.png",
    ]
    image_payload: dict[str, Any] = {}
    for image_path in plot_candidates:
        if image_path.exists():
            image_payload[f"plots/{image_path.stem}"] = wandb.Image(str(image_path))

    if val_dir is not None and val_dir.exists():
        pred_images = sorted(val_dir.glob("val_batch*_pred.jpg"))[:3]
        gt_images = sorted(val_dir.glob("val_batch*_labels.jpg"))[:3]
        for index, image_path in enumerate(pred_images, start=1):
            image_payload[f"val_examples/pred_{index}"] = wandb.Image(str(image_path))
        for index, image_path in enumerate(gt_images, start=1):
            image_payload[f"val_examples/gt_{index}"] = wandb.Image(str(image_path))

    if image_payload:
        run.log(image_payload)

    artifact = wandb.Artifact(name=f"{run.name}_artifacts", type="model")
    file_candidates = [
        run_dir / "args.yaml",
        run_dir / "results.csv",
        run_dir / "weights" / "best.pt",
        run_dir / "weights" / "last.pt",
    ]
    for file_path in file_candidates:
        if file_path.exists():
            artifact.add_file(str(file_path))
    run.log_artifact(artifact)


def attach_wandb_epoch_callbacks(model: Any, run: Any) -> dict[str, int]:
    """Attach live epoch-end callbacks so W&B receives metrics during training."""
    state = {"logged_steps": 0}

    def _numeric_payload(values: dict[str, Any] | None) -> dict[str, float]:
        payload: dict[str, float] = {}
        for key, raw_value in (values or {}).items():
            numeric = to_float(raw_value)
            if numeric is None:
                continue
            payload[str(key)] = numeric
        return payload

    def on_train_epoch_end(trainer: Any) -> None:
        step = int(getattr(trainer, "epoch", 0)) + 1
        payload: dict[str, float] = {}
        payload.update(_numeric_payload(trainer.label_loss_items(trainer.tloss, prefix="train")))
        payload.update(_numeric_payload(getattr(trainer, "lr", {})))
        if payload:
            run.log(payload, step=step)
            state["logged_steps"] = max(state["logged_steps"], step)

    def on_fit_epoch_end(trainer: Any) -> None:
        step = int(getattr(trainer, "epoch", 0)) + 1
        payload = _numeric_payload(getattr(trainer, "metrics", {}))
        if payload:
            run.log(payload, step=step)
            state["logged_steps"] = max(state["logged_steps"], step)

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    return state


def main() -> int:
    """Resolve config, train the model, validate it, and log artifacts."""
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    exact_command = shlex.join(["python", *sys.argv])
    print(f"Exact command: {exact_command}")

    train_cfg_path = args.train_config.resolve()
    data_cfg_path = args.data_config.resolve()

    if not train_cfg_path.exists():
        raise FileNotFoundError(f"Train config not found: {train_cfg_path}")
    if not data_cfg_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_cfg_path}")

    train_cfg = load_yaml(train_cfg_path)
    _ = load_yaml(data_cfg_path)  # Validate readability early.

    defaults = {
        "model": "yolo26s.pt",
        "imgsz": 640,
        "epochs": 100,
        "patience": 20,
        "batch": 16,
        "device": 0,
        "workers": 8,
        "save_period": 5,
        "resume": False,
        "cache": "auto",
        "pretrained": True,
        "project": "runs/train",
        "name": "cracker_yolo26s_baseline",
        "wandb": False,
        "wandb_project": "cracker_detection",
        "wandb_entity": None,
        "wandb_mode": "online",
        "wandb_tags": "",
        "wandb_notes": "",
    }

    merged = {**defaults, **train_cfg}
    overrides = {
        "model": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "patience": args.patience,
        "resume": args.resume,
        "save_period": args.save_period,
        "cache": args.cache,
        "wandb": args.wandb,
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "wandb_mode": args.wandb_mode,
        "wandb_tags": args.wandb_tags,
        "wandb_notes": args.wandb_notes,
    }
    merged = merge_overrides(merged, overrides)

    if args.model is None and args.model_size is not None:
        merged["model"] = MODEL_SIZE_TO_CHECKPOINT[args.model_size]

    if args.name is None and (args.model is not None or args.model_size is not None):
        model_stem = Path(str(merged["model"])).stem
        merged["name"] = f"cracker_{model_stem}_baseline"

    if args.resume_from is not None:
        checkpoint = args.resume_from.resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
        merged["model"] = str(checkpoint)
        merged["resume"] = True

    project_path = Path(str(merged["project"])).resolve()
    cache_mode, cache_reason = resolve_cache_mode(merged.get("cache"), data_cfg_path)
    extra_train_kwargs = resolve_extra_train_kwargs(merged)
    print(f"Cache policy: {cache_reason}")

    train_kwargs = {
        "data": str(data_cfg_path),
        "imgsz": int(merged["imgsz"]),
        "epochs": int(merged["epochs"]),
        "patience": int(merged["patience"]),
        "batch": int(merged["batch"]),
        "device": merged["device"],
        "workers": int(merged["workers"]),
        "save_period": int(merged["save_period"]),
        "resume": bool(merged["resume"]),
        "cache": cache_mode,
        "pretrained": bool(merged["pretrained"]),
        "project": str(project_path),
        "name": str(merged["name"]),
    }
    train_kwargs.update(extra_train_kwargs)

    print_settings(
        {
            "model": merged["model"],
            **train_kwargs,
            "extra_train_args": extra_train_kwargs,
            "wandb": bool(merged["wandb"]),
            "wandb_project": str(merged["wandb_project"]),
            "wandb_mode": str(merged["wandb_mode"]),
        }
    )
    dataset_preflight(data_cfg_path)

    wandb_run = init_wandb_run(
        settings={**merged, "project": str(project_path)},
        data_cfg_path=data_cfg_path,
        exact_command=exact_command,
    )

    model = YOLO(str(merged["model"]))
    wandb_callback_state = {"logged_steps": 0}
    if wandb_run is not None:
        wandb_callback_state = attach_wandb_epoch_callbacks(model=model, run=wandb_run)
        print("W&B: per-epoch live logging callbacks attached.")

    train_results = None
    val_results = None
    metrics: dict[str, float] = {}
    run_dir: Path | None = None
    val_dir: Path | None = None

    try:
        print("\nStarting training...")
        train_results = model.train(**train_kwargs)
        save_dir = getattr(train_results, "save_dir", None)
        if save_dir is not None:
            run_dir = Path(str(save_dir))
            print(f"Training artifacts: {run_dir}")
        else:
            run_dir = project_path / str(train_kwargs["name"])

        print("\nRunning post-training validation...")
        val_name = f"{train_kwargs['name']}_posttrain_val"
        val_results = model.val(
            data=str(data_cfg_path),
            split="val",
            imgsz=train_kwargs["imgsz"],
            batch=train_kwargs["batch"],
            device=train_kwargs["device"],
            project=train_kwargs["project"],
            name=val_name,
            plots=True,
        )

        val_save_dir = getattr(val_results, "save_dir", None)
        if val_save_dir is not None:
            val_dir = Path(str(val_save_dir))
        else:
            val_dir = project_path / val_name

        metrics = extract_detection_metrics(val_results)
        if metrics:
            print("Validation summary:")
            for key in ("precision", "recall", "mAP50", "mAP50-95"):
                value = metrics.get(key)
                if value is not None:
                    print(f"  {key}: {value:.4f}")
        else:
            print("Validation summary unavailable from results object.")

        if wandb_run is not None and run_dir is not None:
            log_wandb_artifacts_and_plots(
                run=wandb_run,
                run_dir=run_dir,
                val_dir=val_dir,
                summary_metrics=metrics,
                log_epoch_metrics_from_csv=wandb_callback_state.get("logged_steps", 0) == 0,
            )
            print(f"W&B: logged epoch steps = {wandb_callback_state.get('logged_steps', 0)}")
    except Exception:
        if wandb_run is not None:
            wandb_run.summary["status"] = "failed"
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    print(f"\nFinal exact command used: {exact_command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
