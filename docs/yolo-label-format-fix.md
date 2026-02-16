# YOLO Label Format Fix Documentation

## Problem Summary

Training YOLO11s-pose failed with error:
```
RuntimeError: No valid images found in labels.cache.
Images with incorrectly formatted labels are ignored.
```

All 7,945 training labels were rejected with:
```
labels require 209 columns each
```

## Root Cause Analysis

### YOLO11s-pose Expected Format (209 columns)
```
class_id x_center y_center width height x1 y1 v1 x2 y2 v2 ... x68 y68 v68
│        │                            │
│        └─ Bounding box (4 values)   └─ 68 keypoints × 3 (x, y, visibility)
│
└─ Class ID (1 value)

Total: 1 + 4 + (68 × 3) = 1 + 4 + 204 = 209 columns
```

### Current Format (205 columns)
```
class_id x1 y1 v1 x2 y2 v2 ... x68 y68 v68
│        │
│        └─ 68 keypoints × 3 (x, y, visibility)
│
└─ Class ID (1 value)

Total: 1 + (68 × 3) = 1 + 204 = 205 columns
```

**Missing:** Bounding box coordinates (4 values: x_center, y_center, width, height)

## Why This Happened

The Phase 01 data processing script (`phase-01-dataset-setup.ipynb`) converted 300W and WFLW datasets to YOLO format but **only included keypoints**, not bounding boxes.

YOLO pose models require:
1. **Bounding box** - For object detection (face detection in this case)
2. **Keypoints** - For pose estimation (68 facial landmarks)

The script assumed YOLO would auto-generate bboxes from keypoints, but YOLO11s-pose expects explicit bbox values.

## Solution

Compute bounding box from keypoint coordinates and insert after class_id.

### Algorithm

```python
def compute_bbox_from_keypoints(keypoints):
    """
    Compute normalized bounding box from keypoints.

    Args:
        keypoints: numpy array shape (68, 2) with normalized coords [0, 1]

    Returns:
        (x_center, y_center, width, height) in normalized coordinates
    """
    # Get min/max of all visible keypoints
    x_min = keypoints[:, 0].min()
    y_min = keypoints[:, 1].min()
    x_max = keypoints[:, 0].max()
    y_max = keypoints[:, 1].max()

    # Add 5% padding around face
    width = (x_max - x_min) * 1.05
    height = (y_max - y_min) * 1.05

    # Compute center
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    # Clamp to [0, 1] (normalized image coordinates)
    x_center = clip(x_center, 0, 1)
    y_center = clip(y_center, 0, 1)
    width = clip(width, 0, 1)
    height = clip(height, 0, 1)

    return x_center, y_center, width, height
```

### Fix Process

1. Read label file (205 columns)
2. Extract class_id and keypoints
3. Compute bbox from keypoints
4. Write new format: `class_id bbox keypoints` (209 columns)
5. Delete cache files to force re-scan

## Implementation

### Option 1: Run Python Script Locally
```bash
cd D:\DoAn_ComputerVision_Nhom4
python scripts/fix-yolo-label-format.py
```

### Option 2: Run in Colab Notebook
Replace **Cell 7** in `phase-02-baseline-yolo11-training.ipynb` with the code from:
```
notebooks/fix-yolo-labels-cell.py
```

Then run:
1. Cell 7 (new fix cell)
2. Verify output shows "209 columns"
3. Continue with training (Cell 8)

## Verification

After running the fix:

```python
# Check sample label
with open('processed/train/labels/sample.txt') as f:
    vals = f.read().strip().split()
print(f"Columns: {len(vals)}")  # Should be 209

# Format breakdown
print(f"Class ID: {vals[0]}")
print(f"BBox: {vals[1:5]}")  # x_center, y_center, width, height
print(f"Keypoints: {len(vals[5:])} values")  # 204 values (68 × 3)
```

Expected output:
```
Columns: 209
Class ID: 0
BBox: ['0.512345', '0.487654', '0.345678', '0.456789']
Keypoints: 204 values
```

## Prevention for Future

Update Phase 01 preprocessing script to include bbox computation:

```python
# In phase-01-dataset-setup.ipynb, update label generation

def convert_to_yolo_format(landmarks, img_width, img_height):
    # Normalize keypoints
    normalized_kpts = landmarks / [img_width, img_height]

    # Compute bbox from keypoints
    x_min = normalized_kpts[:, 0].min()
    y_min = normalized_kpts[:, 1].min()
    x_max = normalized_kpts[:, 0].max()
    y_max = normalized_kpts[:, 1].max()

    width = (x_max - x_min) * 1.05
    height = (y_max - y_min) * 1.05
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    # YOLO format: class bbox keypoints
    label = f"0 {x_center} {y_center} {width} {height}"

    for x, y in normalized_kpts:
        label += f" {x} {y} 2.0"  # visibility=2.0 (visible)

    return label
```

## Related Files

- **Fix script:** `scripts/fix-yolo-label-format.py`
- **Colab cell:** `notebooks/fix-yolo-labels-cell.py`
- **Training notebook:** `notebooks/phase-02-baseline-yolo11-training.ipynb`
- **Config:** `configs/facial_landmarks_68.yaml` (if exists in drive)

## References

- [Ultralytics YOLO Pose Format](https://docs.ultralytics.com/datasets/pose/)
- [YOLO Label Format Specification](https://docs.ultralytics.com/datasets/#yolo-format)

## Summary

✅ **Issue:** Labels missing bounding box (205 cols instead of 209)
✅ **Cause:** Phase 01 script didn't compute bbox from keypoints
✅ **Fix:** Compute bbox and insert after class_id
✅ **Impact:** All 9,896 labels across train/val/test splits
✅ **Status:** Fix scripts created, ready to run
