# Cracker Detection with Ultralytics YOLO26

Minimal, reproducible training project for a custom YOLO detector in Ultralytics YOLO format.

## 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional for experiment tracking:

```bash
wandb login
```

Format and lint the Python codebase with Ruff:

```bash
.venv/bin/ruff format scripts src
.venv/bin/ruff check scripts src --fix
```

## 2. Prepare Dataset Splits

Option A: keep the existing flat YOLO source (`images/` + `labels/`) and create reproducible train/val/test splits:

```bash
python scripts/prepare_dataset.py \
  --source-root /mnt/bkp1/datasets/proactive/naval_group_data/NordTank586x371 \
  --output-root data \
  --seed 42 \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --class-mode merge_0_1_to_0
```

The default class mode `merge_0_1_to_0` maps source classes `0` and `1` into one class (`cracker=0`).

Cleaner alternative for noisy training data:

```bash
python scripts/prepare_dataset.py \
  --source-root /mnt/bkp1/datasets/proactive/naval_group_data/NordTank586x371 \
  --output-root data_clean \
  --seed 42 \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --class-mode merge_0_1_to_0 \
  --tiny-border-box-area 0.001 \
  --border-margin 0.015 \
  --min-train-positive-image-std 6.0 \
  --min-train-negative-image-std 6.0 \
  --max-train-negative-ratio 2.0
```

This keeps validation/test close to the source data, while making the train split less negative-heavy and removing the worst tiny border fragments.

Option B: use DTU annotations as an alternative source mode (without removing Option A).
This mode clones/pulls `https://github.com/imadgohar/DTU-annotations`, downloads all DTU images from Mendeley, and converts selected COCO splits into single-class crack labels:

```bash
python scripts/prepare_dataset.py \
  --source-mode dtu_annotations \
  --source-root /mnt/bkp1/datasets/proactive/naval_group_data/NordTank586x371 \
  --dtu-variant reannotation_d3 \
  --output-root data
```

Notes:
- By default this downloads all DTU images (`hd96prn3nc`) into a local folder and reuses existing files on reruns.
- First run is large (~3 GB of images), so expect it to take some time.
- Downloaded files are stored under `<dtu-images-root>/<file_id>/<filename>` to avoid collisions from repeated names.
- If `--dtu-root` is omitted, DTU annotations are cloned into `<source-root-parent>/DTU-annotations` (same parent folder as your existing dataset source).
- If `--dtu-images-root` is omitted, images are downloaded into `<source-root-parent>/DTU-images-hd96prn3nc` (same parent folder).
- You can point to an existing local image cache with `--dtu-images-root /path/to/images`.
- To skip downloading and use only local images, pass `--no-dtu-download-images`.
- To refresh annotations later, add `--dtu-refresh`.
- You can switch source behavior with `--source-mode flat_yolo|dtu_annotations`.

## 3. Expected Dataset Format

This project expects Ultralytics YOLO detection layout:

```text
data/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Each label file must match its image stem and use YOLO detection rows:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized to `[0, 1]`.

Default class mapping is in `configs/data.yaml`:

```yaml
names:
  0: cracker
```

## 3. Run Dataset Audit

```bash
python scripts/check_dataset.py --data-config configs/data.yaml
```

Audit the cleaned alternative dataset:

```bash
python scripts/check_dataset.py --data-config configs/data_clean.yaml
```

Optional strict mode (non-zero exit on warnings):

```bash
python scripts/check_dataset.py --data-config configs/data.yaml --strict
```

## 4. Train (Smoke Then Full)

Smoke run:

```bash
python scripts/train.py --epochs 5 --name cracker_yolo26s_smoke
```

Full baseline run:

```bash
.venv/bin/python scripts/train.py --train-config configs/train.yaml --data-config configs/data.yaml
```

Recommended retrain on the cleaned alternative:

```bash
.venv/bin/python scripts/train.py --train-config configs/train_yolo26m.yaml --data-config configs/data_clean.yaml --name cracker_yolo26m_clean
```

Larger model baseline (better accuracy, slower training):

```bash
.venv/bin/python scripts/train.py --train-config configs/train_yolo26m.yaml --data-config configs/data.yaml
```

Even larger model option (highest capacity, slowest):

```bash
.venv/bin/python scripts/train.py --train-config configs/train_yolo26l.yaml --data-config configs/data.yaml
```

Stronger domain-shift augmentation preset for `yolo26l`:

```bash
.venv/bin/python scripts/train.py --train-config configs/train_yolo26l_domain_aug.yaml --data-config configs/data_clean.yaml --name cracker_yolo26l_domain_aug
```

Example override:

```bash
python scripts/train.py --epochs 150 --batch 8 --imgsz 896 --device 0
```

Cache overrides (default is `auto` in train configs):

```bash
python scripts/train.py --cache auto   # smart choice based on dataset size + available RAM
python scripts/train.py --cache ram    # force RAM cache (fastest if memory allows)
python scripts/train.py --cache disk   # force disk cache (safer memory usage)
python scripts/train.py --cache false  # disable caching
```

Checkpointing (default `save_period: 5` in train configs):

```bash
python scripts/train.py --save-period 2  # save epoch checkpoints every 2 epochs
python scripts/train.py --save-period -1 # keep only best.pt and last.pt
```

Resume training from checkpoints:

```bash
python scripts/train.py --resume
python scripts/train.py --resume-from runs/train/cracker_yolo26s_baseline/weights/last.pt
```

Weights & Biases tracking (logs epoch metrics, curves, confusion matrices, and best/last checkpoints):

```bash
python scripts/train.py --wandb --wandb-project cracker_detection
```

Offline W&B logging:

```bash
python scripts/train.py --wandb --wandb-mode offline --wandb-project cracker_detection
```

Fast baseline profile (good starting point for quicker iterations):

```bash
python scripts/train.py --model-size s --epochs 60 --cache ram --workers 12 --name cracker_yolo26s_fast
```

Or use model-size aliases directly:

```bash
python scripts/train.py --model-size m --batch 12 --name cracker_yolo26m_custom
```

## 5. Validate Model + Save Examples

```bash
python scripts/validate.py \
  --model runs/train/cracker_yolo26s_baseline/weights/best.pt \
  --data-config configs/data.yaml \
  --name cracker_val \
  --pred-name cracker_val_examples \
  --max-pred-images 50
```

This reports precision, recall, mAP50, mAP50-95 and saves validation prediction examples.

## 6. Plot Performance and Build Visual Report

```bash
python scripts/plot_performance.py \
  --run-dir runs/train/cracker_yolo26s_baseline \
  --pred-dir runs/val/cracker_val_examples \
  --max-example-images 16
```

This writes:
- loss/metric/LR curve PNGs
- `summary.json` and `summary.csv`
- `val_examples_grid.jpg`

## 7. Run Inference

```bash
python scripts/predict.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --source data/images/test
```

Outputs are saved under `runs/predict` by default.
For manual testing in Gradio, keep confidence around `0.25` to `0.40`; `0.05` is intentionally permissive and will surface weak false positives.

## 8. Export Model

```bash
python scripts/export_model.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --format onnx
```

## 9. Gradio Crack Detection API

Launch the modern Gradio app (auto-detects latest `best.pt` if `--model` is omitted):

```bash
.venv/bin/python scripts/gradio_app.py --host 0.0.0.0 --port 7860
```

Launch with a specific model:

```bash
.venv/bin/python scripts/gradio_app.py --model runs/train/cracker_yolo26m_baseline/weights/best.pt --host 0.0.0.0 --port 7860
```

Launch with built-in validation-image browsing and ground-truth comparison:

```bash
.venv/bin/python scripts/gradio_app.py --model runs/train/cracker_yolo26l_baseline/weights/best.pt --data-config configs/data.yaml --dataset-split val --host 0.0.0.0 --port 7860
```

## 10. Push to Hugging Face (Model + App)

Authenticate once:

```bash
huggingface-cli login
```

Push trained model artifacts (`best.pt`, optional curves/metrics, optional ONNX):

```bash
python scripts/push_hf_model.py \
  --repo-id your-username/cracker-yolo26m \
  --model-path runs/train/cracker_yolo26m_baseline/weights/best.pt \
  --include-last
```

Dry-run model push (no upload):

```bash
python scripts/push_hf_model.py \
  --repo-id your-username/cracker-yolo26m \
  --model-path runs/train/cracker_yolo26m_baseline/weights/best.pt \
  --dry-run
```

Push Gradio Space app linked to that model repo:

```bash
python scripts/push_hf_space.py \
  --space-repo-id your-username/crack-detection-studio \
  --model-repo-id your-username/cracker-yolo26m \
  --model-filename best.pt
```

Dry-run Space push (no upload):

```bash
python scripts/push_hf_space.py \
  --space-repo-id your-username/crack-detection-studio \
  --model-repo-id your-username/cracker-yolo26m \
  --dry-run
```

Test locally before pushing app:

```bash
.venv/bin/python scripts/gradio_app.py --model runs/train/cracker_yolo26m_baseline/weights/best.pt --host 127.0.0.1 --port 7860
```

## Recommended Next Experiments

- Compare `yolo26n` vs `yolo26s`
- Compare image size `640` vs `896`
- Increase data diversity (lighting, backgrounds, viewpoints)
- Add class split only if needed later (e.g., crack types or defect categories)
