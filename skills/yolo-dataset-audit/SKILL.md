---
name: yolo-dataset-audit
description: Audit Ultralytics YOLO detection datasets before training. Use when checking dataset structure, image-label alignment, empty labels, bad class ids, missing files, class imbalance, and when suggesting concrete dataset fixes.
---

# YOLO Dataset Audit

Run the dataset sanity check script first:

```bash
python scripts/check_dataset.py --data-config configs/data.yaml
```

Use strict mode when gating experiments:

```bash
python scripts/check_dataset.py --data-config configs/data.yaml --strict
```

Inspect and report:

- Missing label files for images
- Orphan label files without images
- Empty labels (valid negatives vs accidental misses)
- Invalid rows (not 5 fields)
- Bad class ids outside configured `names`
- Bounding boxes outside `[0, 1]`
- Class count imbalance

Suggest fixes succinctly:

- Create missing labels (empty labels for true negatives)
- Remove or relink orphan labels
- Normalize malformed annotation rows
- Correct class mapping to match `configs/data.yaml`
- Improve balance with targeted data collection/augmentation
