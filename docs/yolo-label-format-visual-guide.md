# YOLO Label Format Fix - Visual Guide

## Label Structure Comparison

### ❌ Current Format (205 columns) - REJECTED by YOLO
```
┌────────┬──────────────────────────────────────────────────┐
│Class ID│           68 Keypoints (x, y, v)                 │
└────────┴──────────────────────────────────────────────────┘
   1        +                204 values                      = 205 total

Example:
0 0.234 0.456 2.0 0.235 0.458 2.0 ... 0.789 0.654 2.0
```

### ✅ Required Format (209 columns) - ACCEPTED by YOLO
```
┌────────┬─────────────────────┬──────────────────────────────────────────────────┐
│Class ID│   Bounding Box      │           68 Keypoints (x, y, v)                 │
│        │ (x_c, y_c, w, h)    │                                                  │
└────────┴─────────────────────┴──────────────────────────────────────────────────┘
   1     +        4            +                204 values                          = 209 total

Example:
0 0.512 0.487 0.345 0.456 0.234 0.456 2.0 0.235 0.458 2.0 ... 0.789 0.654 2.0
  │     │     │     │     │
  │     │     │     │     └─ Start of keypoints (same as before)
  │     │     │     └─ Bounding box height
  │     │     └─ Bounding box width
  │     └─ Bounding box y-center
  └─ Bounding box x-center
```

## Bounding Box Computation

### Input: 68 Keypoints
```
      0 ─────────────────────── 640px
      │
      │    • • • • •  (jaw points)
      │   •         •
      │  •    • •    • (eyebrows)
      │  • • • • • • • (left eye)
      │  • • • • • • • (right eye)
      │     •   •   •   (nose)
      │     • • • • •   (mouth)
      │
    480px
```

### Step 1: Find Bounds
```python
x_coords = [0.234, 0.235, ..., 0.789]  # All x values
y_coords = [0.456, 0.458, ..., 0.654]  # All y values

x_min = min(x_coords)  # 0.210
y_min = min(y_coords)  # 0.320
x_max = max(x_coords)  # 0.814
y_max = max(y_coords)  # 0.654
```

### Step 2: Compute Raw Box
```
      0 ─────────────────────── 1.0
      │
  y_min (0.320) ┌─────────┐
      │         │ FACE    │
      │         │  BBOX   │
      │         │         │
  y_max (0.654) └─────────┘
      │     x_min    x_max
      1.0  (0.210)  (0.814)

width  = x_max - x_min = 0.604
height = y_max - y_min = 0.334
```

### Step 3: Add Padding (5%)
```python
width  = width  * 1.05 = 0.634
height = height * 1.05 = 0.351
```

### Step 4: Compute Center
```python
x_center = (x_min + x_max) / 2 = 0.512
y_center = (y_min + y_max) / 2 = 0.487
```

### Final Bounding Box
```
x_center = 0.512
y_center = 0.487
width    = 0.634
height   = 0.351
```

## Why YOLO Needs Both

### Object Detection (Bounding Box)
```
┌─────────────────────────────────┐
│                                 │
│    ┌─────────────┐              │
│    │   FACE      │ ← Detected   │
│    │   0.512,    │   with bbox  │
│    │   0.487     │              │
│    └─────────────┘              │
│                                 │
└─────────────────────────────────┘
```

### Pose Estimation (Keypoints)
```
┌─────────────────────────────────┐
│                                 │
│    ┌─────────────┐              │
│    │  • • • • •  │ ← 68 facial │
│    │ •         • │   landmarks │
│    │•    • •    •│              │
│    └─────────────┘              │
│                                 │
└─────────────────────────────────┘
```

## Fix Algorithm Flowchart

```
START
  │
  ├─ Read label file
  │
  ├─ Count columns
  │   │
  │   ├─ 205? → Need fix
  │   ├─ 209? → Already OK
  │   └─ Other? → Error
  │
  ├─ Extract data
  │   ├─ class_id = vals[0]
  │   └─ keypoints = vals[1:205].reshape(68, 3)
  │
  ├─ Compute bbox
  │   ├─ Find x_min, x_max, y_min, y_max
  │   ├─ Add 5% padding
  │   └─ Compute center
  │
  ├─ Build new label
  │   └─ class_id + bbox + keypoints = 209 columns
  │
  ├─ Verify length = 209
  │
  ├─ Write to file
  │
  └─ Delete cache
     │
     END
```

## Visual: Before vs After

### Before (Cell 18 in notebook)
```
train: Scanning labels... 78/7945 [00:05<01:40]
train: labels.txt: ignoring corrupt image/label: labels require 209 columns each
train: labels.txt: ignoring corrupt image/label: labels require 209 columns each
...
RuntimeError: No valid images found in labels.cache
```

### After (Run fix script)
```
Fixing train: 100%|██████████| 7945/7945 [00:45<00:00]
✅ Fixed: 7945 files (205 → 209 cols)
Cache deleted ✅

train: Scanning labels... 7945/7945 [00:15<00:00]
train: New cache created: labels.cache ✅
Epoch 1/30: 100%|██████████| 248/248 [00:45<00:00]
🎉 TRAINING STARTED!
```

## File Examples

### Before Fix
```txt
# processed/train/labels/sample.txt
0 0.234 0.456 2.0 0.235 0.458 2.0 0.236 0.460 2.0 ... 0.789 0.654 2.0
│ └─────────────────────────────────────────────────────────────────┘
│                          204 values (68 × 3)
└─ class_id

Total: 205 columns ❌
```

### After Fix
```txt
# processed/train/labels/sample.txt
0 0.512 0.487 0.634 0.351 0.234 0.456 2.0 0.235 0.458 2.0 ... 0.789 0.654 2.0
│ └─────────────────────┘ └──────────────────────────────────────────────────┘
│       Bounding box                      204 values (68 × 3)
└─ class_id

Total: 209 columns ✅
```

## Summary

| Aspect | Before | After |
|--------|--------|-------|
| **Columns** | 205 | 209 |
| **Format** | `class keypoints` | `class bbox keypoints` |
| **YOLO Status** | ❌ Rejected | ✅ Accepted |
| **Training** | ❌ Fails | ✅ Works |
| **Missing** | Bounding box | Nothing |
| **Files Affected** | 9,896 labels | All fixed |

## Implementation

See `scripts/fix-yolo-label-format.py` or `notebooks/fix-yolo-labels-cell.py` for implementation.

```python
# Core fix logic (simplified)
for label_file in all_labels:
    vals = read_label(label_file)

    if len(vals) == 205:
        class_id = vals[0]
        keypoints = vals[1:].reshape(68, 3)

        bbox = compute_bbox_from_keypoints(keypoints[:, :2])

        new_label = f"{class_id} {bbox} {keypoints}"

        write_label(label_file, new_label)
```

---

**Visual guide complete.** Use this for reference when explaining the fix to others.
