---
name: yolo-train-baseline
description: Train a baseline Ultralytics detector with yolo26s.pt using configs/train.yaml and configs/data.yaml. Use when starting transfer-learning runs and when overriding epochs, batch, imgsz, device, project, and run name.
---

# YOLO Train Baseline

Run baseline training with config defaults:

```bash
python scripts/train.py --train-config configs/train.yaml --data-config configs/data.yaml
```

Override key settings when needed:

```bash
python scripts/train.py --epochs 150 --batch 8 --imgsz 896 --device 0 --project runs/train --name cracker_exp_896
```

Always log and verify before launch:

- Model checkpoint (`yolo26s.pt` by default)
- Data config path
- Core hyperparameters (epochs, batch, imgsz, patience)
- Device and worker settings
- Output `project/name`

Print and keep the final exact command used for reproducibility.
