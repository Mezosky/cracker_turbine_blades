---
name: yolo-inference-export
description: Run trained YOLO inference on image folders, save visualized predictions, and export trained weights (ONNX by default) for deployment.
---

# YOLO Inference And Export

Run folder inference and save visual outputs:

```bash
python scripts/predict.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --source data/images/test
```

Tune inference behavior when needed:

```bash
python scripts/predict.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --source data/images/test --conf 0.2 --iou 0.5 --imgsz 640
```

Export best model (ONNX default):

```bash
python scripts/export_model.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --format onnx
```

Report where predictions and exported artifacts are saved.
