---
name: yolo-eval-and-error-analysis
description: Validate trained YOLO models, summarize mAP50, mAP50-95, precision, and recall, save example validation predictions, and guide manual error analysis for common detection failure modes.
---

# YOLO Eval And Error Analysis

Run validation and metrics summary:

```bash
python scripts/validate.py --model runs/train/cracker_yolo26s_baseline/weights/best.pt --data-config configs/data.yaml
```

Review core metrics:

- `precision`
- `recall`
- `mAP50`
- `mAP50-95`

Save and inspect validation prediction examples to diagnose:

- False negatives on small/low-contrast objects
- False positives from texture clutter
- Duplicate detections
- Poor localization (box drift)
- Border and occlusion failures

Use findings to define the next targeted experiment rather than changing many knobs at once.
