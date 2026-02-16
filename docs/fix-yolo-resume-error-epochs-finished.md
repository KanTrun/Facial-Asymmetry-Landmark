# Fix: YOLO Resume Error - "training to 30 epochs is finished, nothing to resume"

## Error Message

```
AssertionError: /content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/yolo11s_baseline/weights/last.pt
training to 30 epochs is finished, nothing to resume.
Start a new training without resuming, i.e. 'yolo train model=/content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/yolo11s_baseline/weights/last.pt'
```

## Root Cause

When you use `resume=True` with `epochs=50`, YOLO compares:
- **Checkpoint's original epochs:** 30 (stored in the checkpoint file)
- **Your new epochs parameter:** 50

YOLO checks: `start_epoch > 0` where `start_epoch = checkpoint_epoch + 1 = 31`

But then it checks if there's anything to resume by comparing against the checkpoint's **original epochs value** (30), not your new value (50).

The assertion fails because YOLO thinks: "You trained to 30 epochs and finished, nothing to resume to 30 epochs again."

## Why This Happens

The checkpoint file stores the **complete training configuration**, including:
```python
checkpoint = {
    'epoch': 30,          # Last completed epoch
    'model': ...,         # Model weights
    'optimizer': ...,     # Optimizer state
    'args': {
        'epochs': 30,     # ⚠️ Original epochs value stored here
        'batch': 32,
        # ... all other config
    }
}
```

When you use `resume=True`, YOLO loads this config and sees `epochs=30` from the checkpoint, **not** your new `epochs=50`.

## Solution

There are **two ways** to continue training from 30 to 50 epochs:

### Option 1: New Training Run (Recommended for Small Increases)

Load the checkpoint as a model and train with new epochs value:

```python
from ultralytics import YOLO

# Load checkpoint
model = YOLO('checkpoints/yolo11s_baseline/weights/last.pt')

# Train with NEW epochs value
results = model.train(
    data='configs/facial_landmarks_68.yaml',
    epochs=50,              # NEW target
    batch=32,
    # ... same hyperparameters as baseline ...
    warmup_epochs=0.0,      # Skip warmup (already trained)
    project='checkpoints',
    name='yolo11s_50epochs', # NEW name (don't overwrite baseline)
    exist_ok=True
)
```

**Result:**
- Epoch counter shows: 1/50, 2/50, ..., 50/50
- But weights start from epoch 30 quality
- First epoch: ~36 min (dataset scan overhead)
- Epochs 2-20: ~4 min each
- Total time: ~1.5 hours

**Pros:**
- Simple and reliable
- Works for any epochs increase
- Saves to new folder (preserves baseline)

**Cons:**
- Epoch counter resets to 1
- First epoch has scanning overhead (~36 min)
- Optimizer state resets (minor impact for small increases)

### Option 2: Manual Checkpoint Editing (Advanced)

If you want true resume behavior (31/50, 32/50, etc.), you need to edit the checkpoint:

```python
import torch

# Load checkpoint
ckpt = torch.load('checkpoints/yolo11s_baseline/weights/last.pt')

# Update epochs in stored args
ckpt['train_args']['epochs'] = 50

# Save modified checkpoint
torch.save(ckpt, 'checkpoints/yolo11s_baseline/weights/last_50ep.pt')

# Now resume works
from ultralytics import YOLO
model = YOLO('checkpoints/yolo11s_baseline/weights/last_50ep.pt')
results = model.train(
    resume=True,  # This will now work
    epochs=50     # Must match checkpoint
)
```

**Result:**
- Epoch counter shows: 31/50, 32/50, ..., 50/50 ✅
- Preserves optimizer state ✅
- No scanning overhead ✅

**Pros:**
- True continuation (correct epoch numbers)
- Preserves optimizer momentum
- Fast (no dataset scan)

**Cons:**
- Requires manual checkpoint editing
- More complex
- Risk of corrupting checkpoint if done wrong

## Recommended Approach for Your Case (30 → 50 epochs)

Since you only need 20 more epochs, **use Option 1** (new training run):

```python
from ultralytics import YOLO
from pathlib import Path
import time

PROJECT_ROOT = '/content/drive/MyDrive/CV_Project_Facial_Landmarks'
baseline_ckpt = f'{PROJECT_ROOT}/checkpoints/yolo11s_baseline/weights/last.pt'

# Load model from checkpoint
model = YOLO(baseline_ckpt)

# Train to 50 total epochs
results = model.train(
    data=f'{PROJECT_ROOT}/configs/facial_landmarks_68.yaml',
    epochs=50,              # Target 50 total
    batch=32,
    imgsz=640,
    device=0,
    workers=8,
    cache=False,
    amp=True,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=0.0,      # ⭐ Skip warmup
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=0.0,
    val=True,
    save=True,
    save_period=5,
    patience=20,
    project=f'{PROJECT_ROOT}/checkpoints',
    name='yolo11s_50epochs',  # ⭐ NEW name
    exist_ok=True,
    verbose=True
)
```

**Expected output:**
```
Starting training for 50 epochs...

      Epoch    GPU_mem   box_loss  pose_loss  kobj_loss   cls_loss   dfl_loss
       1/50     8.73G     0.5291      6.383    0.03117     0.5326      0.887  # First epoch: 36 min
       2/50     8.73G     0.5190      6.201    0.03080     0.5280      0.875  # ~4 min
       3/50     8.73G     0.5100      6.120    0.03050     0.5250      0.865  # ~4 min
       ...
      50/50    8.73G     0.4500      5.500    0.02900     0.5000      0.820  # ~4 min
```

**Time estimate:**
- Epoch 1: 36 minutes (dataset scan)
- Epochs 2-50: 49 × 4 min = 196 min (~3.3 hours)
- **Total: ~4 hours**

## Key Differences: resume=True vs New Training

| Aspect | `resume=True` | New Training (Option 1) |
|--------|---------------|-------------------------|
| Works when epochs < checkpoint? | ❌ Error | ✅ Works |
| Works when epochs > checkpoint? | ❌ Error (see note) | ✅ Works |
| Epoch counter | 31/50, 32/50 | 1/50, 2/50 |
| Optimizer state | Preserved | Reset |
| Learning rate | Continues schedule | Restarts schedule |
| Dataset scan | No overhead | ~36 min first epoch |
| Warmup | Not reapplied | Can skip with warmup_epochs=0 |
| Checkpoint folder | Same name | New name recommended |

**Note:** `resume=True` only works when `new_epochs > checkpoint_epochs` **AND** you edit the checkpoint to update the stored epochs value.

## Common Mistakes

### ❌ Mistake 1: Using resume=True with different epochs

```python
model = YOLO('last.pt')  # Trained to 30 epochs
model.train(epochs=50, resume=True)  # Error!
```

Error: "training to 30 epochs is finished, nothing to resume"

### ❌ Mistake 2: Thinking resume=True adds epochs

```python
model.train(epochs=20, resume=True)  # Does NOT mean "add 20 more"
```

This means: "resume training TO 20 total epochs" (not ADD 20)

### ✅ Correct: Load and train with new target

```python
model = YOLO('last.pt')
model.train(epochs=50)  # Train TO 50 total epochs
```

## Summary

**Your specific case:**
- Trained: 30 epochs ✅
- Want: 50 total epochs (20 more)
- Solution: Load checkpoint and train with `epochs=50` (without `resume=True`)
- Time: ~4 hours (36 min first epoch + 49×4 min)
- Output: New checkpoint folder `yolo11s_50epochs`

**Key insight:**
- `resume=True` is for **resuming interrupted training**, not for changing the total epochs target
- To train more epochs than original, load the checkpoint as a model and train with new epochs value
- Accept the ~36 min overhead on first epoch (for small increases like 20 epochs, it's acceptable)
- For large increases (e.g., 30 → 150), consider manual checkpoint editing to avoid overhead

## Copy-Paste Solution

Replace your Cell 8A code with this:

```python
from ultralytics import YOLO
import time

PROJECT_ROOT = '/content/drive/MyDrive/CV_Project_Facial_Landmarks'

# Load checkpoint
model = YOLO(f'{PROJECT_ROOT}/checkpoints/yolo11s_baseline/weights/last.pt')

print("=" * 60)
print("TRAINING: 30 → 50 EPOCHS")
print("=" * 60)

start_time = time.time()

# Train to 50 total epochs
results = model.train(
    data=f'{PROJECT_ROOT}/configs/facial_landmarks_68.yaml',
    epochs=50,
    batch=32,
    imgsz=640,
    device=0,
    workers=8,
    cache=False,
    amp=True,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=0.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=0.0,
    val=True,
    save=True,
    save_period=5,
    patience=20,
    project=f'{PROJECT_ROOT}/checkpoints',
    name='yolo11s_50epochs',
    exist_ok=True
)

elapsed = time.time() - start_time
print(f"\n✅ Complete! Time: {elapsed/3600:.1f}h")
print(f"📁 Checkpoint: {PROJECT_ROOT}/checkpoints/yolo11s_50epochs/weights/best.pt")
```

This will work correctly and train from your 30-epoch checkpoint to 50 total epochs.
