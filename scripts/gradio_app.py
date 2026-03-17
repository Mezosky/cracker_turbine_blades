#!/usr/bin/env python3
"""Launch a Gradio interface for crack detection with trained YOLO weights."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    default_best_model_path,
    infer_labels_dir,
    label_path_for_image,
    load_yaml,
    normalize_names,
    resolve_split_dir,
)


@dataclass
class DatasetExamples:
    """Resolved dataset images and metadata for the Gradio validation browser."""

    split: str
    images_dir: Path
    choices: list[str]
    paths_by_choice: dict[str, Path]
    class_names: dict[int, str]


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the Gradio app."""
    parser = argparse.ArgumentParser(
        description="Launch a modern Gradio UI for crack detection with YOLO26."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to YOLO model (.pt). If omitted, auto-detect latest best.pt.",
    )
    parser.add_argument("--device", type=str, default="0", help="Inference device (e.g., 0, cpu).")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="val",
        choices=("train", "val", "test"),
        help="Dataset split shown inside the validation browser tab.",
    )
    parser.add_argument(
        "--max-dataset-images",
        type=int,
        default=200,
        help="Maximum number of dataset images exposed inside the browser tab.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Enable a public share link.")
    return parser.parse_args()


def discover_model_path(explicit_model: Path | None) -> Path:
    """Resolve an explicit model path or auto-detect the newest ``best.pt``."""
    if explicit_model is not None:
        resolved = explicit_model.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Model file not found: {resolved}")
        return resolved

    candidates: list[Path] = []

    default_path = default_best_model_path().resolve()
    if default_path.exists():
        candidates.append(default_path)

    for pattern in (
        "runs/train/*/weights/best.pt",
        "runs/detect/runs/train/*/weights/best.pt",
    ):
        candidates.extend(Path.cwd().glob(pattern))

    if not candidates:
        raise FileNotFoundError(
            "No trained model found. Train first or pass --model /path/to/best.pt"
        )

    unique_candidates = sorted(set(path.resolve() for path in candidates))
    best = max(unique_candidates, key=lambda path: path.stat().st_mtime)
    return best


def build_rows(result: Any) -> list[list[Any]]:
    """Convert Ultralytics result boxes into a table-friendly structure."""
    rows: list[list[Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return rows

    xyxy = boxes.xyxy.cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    class_ids = boxes.cls.cpu().tolist()
    names = getattr(result, "names", {})

    for idx, (box, conf, class_id) in enumerate(zip(xyxy, confs, class_ids), start=1):
        class_id_int = int(class_id)
        class_name = (
            names.get(class_id_int, f"class_{class_id_int}")
            if isinstance(names, dict)
            else str(class_id_int)
        )
        x1, y1, x2, y2 = [round(float(value), 1) for value in box]
        rows.append(
            [
                idx,
                class_name,
                round(float(conf), 4),
                x1,
                y1,
                x2,
                y2,
            ]
        )

    return rows


def discover_dataset_examples(
    data_config_path: Path,
    split: str,
    max_dataset_images: int,
) -> DatasetExamples | None:
    """Resolve dataset images for the built-in validation browser tab."""
    if not data_config_path.exists():
        return None

    data_cfg = load_yaml(data_config_path)
    images_dir = resolve_split_dir(data_cfg, data_config_path, split)
    if images_dir is None or not images_dir.exists():
        return None

    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
    )
    if not image_paths:
        return None

    chosen_paths = image_paths[: max(max_dataset_images, 1)]
    paths_by_choice = {path.relative_to(images_dir).as_posix(): path for path in chosen_paths}
    class_names = normalize_names(data_cfg.get("names", {}))
    return DatasetExamples(
        split=split,
        images_dir=images_dir,
        choices=sorted(paths_by_choice),
        paths_by_choice=paths_by_choice,
        class_names=class_names,
    )


def render_ground_truth(
    image_path: Path,
    dataset_examples: DatasetExamples,
) -> Any:
    """Render ground-truth boxes for one dataset image."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError(
            "Pillow is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    labels_dir = infer_labels_dir(dataset_examples.images_dir)
    label_path = label_path_for_image(image_path, dataset_examples.images_dir, labels_dir)

    with Image.open(image_path) as image:
        canvas = image.convert("RGB")

    if not label_path.exists():
        return canvas

    drawer = ImageDraw.Draw(canvas)
    image_width, image_height = canvas.size

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        try:
            class_id = int(float(parts[0]))
            xc, yc, width, height = [float(value) for value in parts[1:]]
        except ValueError:
            continue

        x1 = (xc - (width / 2.0)) * image_width
        y1 = (yc - (height / 2.0)) * image_height
        x2 = (xc + (width / 2.0)) * image_width
        y2 = (yc + (height / 2.0)) * image_height

        drawer.rectangle((x1, y1, x2, y2), outline=(255, 190, 20), width=3)
        class_name = dataset_examples.class_names.get(class_id, f"class_{class_id}")
        drawer.text((x1 + 4, max(y1 - 16, 2)), f"gt: {class_name}", fill=(255, 220, 90))

    return canvas


def make_ui(
    model: Any,
    model_path: Path,
    device: str,
    default_imgsz: int,
    default_conf: float,
    default_iou: float,
    dataset_examples: DatasetExamples | None,
) -> tuple[Any, str]:
    """Create the Gradio interface and CSS theme for interactive inference."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    css = """
    .gradio-container {
      background: radial-gradient(1200px 600px at 5% 0%, #0f172a 0%, #111827 35%, #030712 100%);
    }
    .hero {
      background: linear-gradient(135deg, #0ea5e9 0%, #22d3ee 45%, #34d399 100%);
      border-radius: 18px;
      padding: 18px 22px;
      color: #00111a;
      box-shadow: 0 12px 30px rgba(34, 211, 238, 0.25);
      margin-bottom: 12px;
    }
    .glass {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.15);
      border-radius: 14px;
      padding: 10px;
    }
    .section-note {
      color: #cbd5e1;
      font-size: 13px;
      margin-top: 4px;
    }
    """

    def infer_image(
        image: Any,
        conf_threshold: float,
        iou_threshold: float,
        image_size: int,
    ) -> tuple[Any, list[list[Any]], str]:
        """Run inference for one image and return rendered outputs."""
        if image is None:
            return None, [], "Upload an image to start detection."

        results = model.predict(
            source=image,
            conf=float(conf_threshold),
            iou=float(iou_threshold),
            imgsz=int(image_size),
            device=device,
            verbose=False,
        )
        result = results[0]

        rendered = result.plot()
        rendered_rgb = rendered[..., ::-1]

        rows = build_rows(result)
        n_det = len(rows)
        if n_det == 0:
            summary = "No crack detections found at this confidence threshold."
        else:
            avg_conf = sum(row[2] for row in rows) / n_det
            summary = f"Detected **{n_det} crack box(es)**. Mean confidence: **{avg_conf:.3f}**."

        return rendered_rgb, rows, summary

    def infer_uploaded_image(
        image: Any,
        conf_threshold: float,
        iou_threshold: float,
        image_size: int,
    ) -> tuple[Any, list[list[Any]], str]:
        """Run inference for one manually uploaded image."""
        return infer_image(image, conf_threshold, iou_threshold, image_size)

    def pick_random_dataset_choice() -> str | None:
        """Return a random dataset image choice for the browser tab."""
        if dataset_examples is None or not dataset_examples.choices:
            return None
        return random.choice(dataset_examples.choices)

    def run_dataset_image(
        choice: str | None,
        conf_threshold: float,
        iou_threshold: float,
        image_size: int,
    ) -> tuple[Any, Any, Any, list[list[Any]], str]:
        """Load one dataset image, show GT, and run model inference on it."""
        if dataset_examples is None or not choice:
            return None, None, None, [], "No dataset image selected."

        image_path = dataset_examples.paths_by_choice.get(choice)
        if image_path is None:
            return None, None, None, [], "Selected dataset image was not found."

        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required. Install dependencies with: pip install -r requirements.txt"
            ) from exc

        with Image.open(image_path) as image:
            original = image.convert("RGB")

        gt_image = render_ground_truth(image_path=image_path, dataset_examples=dataset_examples)
        predicted_image, rows, summary = infer_image(
            original,
            conf_threshold,
            iou_threshold,
            image_size,
        )
        summary = f"**Dataset image**: `{choice}`  \n{summary}"
        return original, gt_image, predicted_image, rows, summary

    with gr.Blocks(title="Crack Detector") as demo:
        gr.HTML(
            """
            <div class='hero'>
              <h1 style='margin:0;font-size:28px'>Crack Detection Studio</h1>
              <p style='margin:6px 0 0 0;font-size:14px'>Upload one image and get instant crack localization from YOLO26.</p>
            </div>
            """
        )

        gr.Markdown(f"**Loaded model**: `{model_path}`  \\n**Device**: `{device}`")

        with gr.Tabs():
            with gr.Tab("Upload Image"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["glass"]):
                        input_image = gr.Image(type="pil", label="Upload Image")
                        conf_slider = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=default_conf,
                            step=0.01,
                            label="Confidence Threshold",
                        )
                        iou_slider = gr.Slider(
                            minimum=0.1,
                            maximum=0.9,
                            value=default_iou,
                            step=0.01,
                            label="IoU Threshold",
                        )
                        imgsz_slider = gr.Slider(
                            minimum=320,
                            maximum=1280,
                            value=default_imgsz,
                            step=32,
                            label="Inference Image Size",
                        )
                        run_button = gr.Button("Detect Cracks", variant="primary")

                    with gr.Column(scale=1, elem_classes=["glass"]):
                        output_image = gr.Image(type="numpy", label="Predicted Crack Positions")
                        output_table = gr.Dataframe(
                            headers=["id", "class", "confidence", "x1", "y1", "x2", "y2"],
                            datatype=[
                                "number",
                                "str",
                                "number",
                                "number",
                                "number",
                                "number",
                                "number",
                            ],
                            row_count=8,
                            column_count=(7, "fixed"),
                            label="Detections",
                        )
                        summary_md = gr.Markdown("Upload an image to start detection.")

                run_button.click(
                    fn=infer_uploaded_image,
                    inputs=[input_image, conf_slider, iou_slider, imgsz_slider],
                    outputs=[output_image, output_table, summary_md],
                )
                input_image.change(
                    fn=infer_uploaded_image,
                    inputs=[input_image, conf_slider, iou_slider, imgsz_slider],
                    outputs=[output_image, output_table, summary_md],
                )

            if dataset_examples is not None and dataset_examples.choices:
                with gr.Tab(f"{dataset_examples.split.title()} Images"):
                    gr.Markdown(
                        (
                            f"Browse `{dataset_examples.split}` images from "
                            f"`{dataset_examples.images_dir}` and compare ground truth vs predictions."
                        ),
                        elem_classes=["section-note"],
                    )

                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["glass"]):
                            dataset_choice = gr.Dropdown(
                                choices=dataset_examples.choices,
                                value=dataset_examples.choices[0],
                                label=f"Select {dataset_examples.split} image",
                            )
                            random_button = gr.Button(
                                f"Random {dataset_examples.split.title()} Image",
                                variant="secondary",
                            )
                            dataset_conf_slider = gr.Slider(
                                minimum=0.05,
                                maximum=0.95,
                                value=default_conf,
                                step=0.01,
                                label="Confidence Threshold",
                            )
                            dataset_iou_slider = gr.Slider(
                                minimum=0.1,
                                maximum=0.9,
                                value=default_iou,
                                step=0.01,
                                label="IoU Threshold",
                            )
                            dataset_imgsz_slider = gr.Slider(
                                minimum=320,
                                maximum=1280,
                                value=default_imgsz,
                                step=32,
                                label="Inference Image Size",
                            )
                            dataset_run_button = gr.Button(
                                "Run On Selected Image",
                                variant="primary",
                            )

                        with gr.Column(scale=2, elem_classes=["glass"]):
                            with gr.Row():
                                dataset_original = gr.Image(
                                    type="pil",
                                    label="Original Dataset Image",
                                )
                                dataset_gt = gr.Image(
                                    type="pil",
                                    label="Ground Truth Boxes",
                                )
                            dataset_pred = gr.Image(
                                type="numpy",
                                label="Predicted Crack Positions",
                            )
                            dataset_table = gr.Dataframe(
                                headers=["id", "class", "confidence", "x1", "y1", "x2", "y2"],
                                datatype=[
                                    "number",
                                    "str",
                                    "number",
                                    "number",
                                    "number",
                                    "number",
                                    "number",
                                ],
                                row_count=8,
                                column_count=(7, "fixed"),
                                label="Detections",
                            )
                            dataset_summary = gr.Markdown("Select a dataset image to inspect.")

                    dataset_inputs = [
                        dataset_choice,
                        dataset_conf_slider,
                        dataset_iou_slider,
                        dataset_imgsz_slider,
                    ]
                    dataset_outputs = [
                        dataset_original,
                        dataset_gt,
                        dataset_pred,
                        dataset_table,
                        dataset_summary,
                    ]

                    dataset_choice.change(
                        fn=run_dataset_image,
                        inputs=dataset_inputs,
                        outputs=dataset_outputs,
                    )
                    dataset_run_button.click(
                        fn=run_dataset_image,
                        inputs=dataset_inputs,
                        outputs=dataset_outputs,
                    )
                    random_button.click(
                        fn=pick_random_dataset_choice,
                        outputs=[dataset_choice],
                    ).then(
                        fn=run_dataset_image,
                        inputs=dataset_inputs,
                        outputs=dataset_outputs,
                    )

    return demo, css


def main() -> int:
    """Start the Gradio server with the requested model and runtime settings."""
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    model_path = discover_model_path(args.model)
    print(f"Using model: {model_path}")
    print(f"Device: {args.device}")

    data_config_path = args.data_config.resolve()
    dataset_examples = discover_dataset_examples(
        data_config_path=data_config_path,
        split=args.dataset_split,
        max_dataset_images=args.max_dataset_images,
    )
    if dataset_examples is not None:
        print(
            f"Dataset browser: loaded {len(dataset_examples.choices)} "
            f"{dataset_examples.split} images from {dataset_examples.images_dir}"
        )
    else:
        print(f"Dataset browser: no images found from data config {data_config_path}")

    model = YOLO(str(model_path))
    app, app_css = make_ui(
        model=model,
        model_path=model_path,
        device=args.device,
        default_imgsz=args.imgsz,
        default_conf=args.conf,
        default_iou=args.iou,
        dataset_examples=dataset_examples,
    )

    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=app_css,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
