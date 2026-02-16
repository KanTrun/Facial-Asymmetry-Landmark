# YOLO Training Optimization: Local SSD Copy

## Problem

Training YOLO11s-pose on Google Colab with Google Drive mounted dataset:
- Dataset scanning: 4-5 hours for 7,945 images
- Scanning speed: 2.1s/image
- Root cause: Google Drive FUSE mount has poor small-file I/O (ping: 5-10ms, read: 1 MB/s)

## Solution

Copy dataset to local SSD (`/content/`) before training.

## Implementation

### Cell 8A: Continuation Training (30 → 50 epochs)

**Features:**
1. Copy dataset from Google Drive to `/content/processed/` (5-10 min)
2. Create local YAML config pointing to local paths
3. Train with local data (no `cache=True` needed)

**Performance:**
- Copy time: 5-10 minutes (one-time)
- Scan time: 5-10 minutes (vs 4 hours = 96% improvement)
- Training: ~4 min/epoch × 20 epochs = 80 min
- **Total: ~1.7 hours** (vs 4.5+ hours)

### Cell 9A: Resume Training (If Interrupted)

**Features:**
1. Check if local copy exists, re-copy if needed
2. Load last checkpoint and resume from current epoch
3. Continue training to 50 epochs

**Use case:** If Colab session disconnects during training

## Performance Comparison

| Metric | Google Drive | Local SSD | Improvement |
|--------|-------------|-----------|-------------|
| Scan time (first epoch) | 4-5 hours | 5-10 min | 96% faster |
| Subsequent epochs | 4-5 hours | ~4 min | 98% faster |
| Storage required | 0 GB | ~5 GB | Ephemeral |
| Session resilience | Persistent | Ephemeral | Re-copy if disconnect |

## Trade-offs

**Advantages:**
- ✅ 96% faster dataset scanning
- ✅ No RAM overhead (vs `cache=True`)
- ✅ Simple implementation (1 copy command)
- ✅ Works for any dataset size

**Disadvantages:**
- ⚠️ 5-10 min copy overhead per session
- ⚠️ Requires ~5 GB Colab disk space
- ⚠️ Must re-copy if session disconnects

## Usage

### First-time training (Cell 8A):
```python
# Run Cell 8A
# It will:
# 1. Copy dataset to /content/processed/
# 2. Create /content/facial_landmarks_68_local.yaml
# 3. Train from epoch 1 to 50
```

### Resume interrupted training (Cell 9A):
```python
# Run Cell 9A
# It will:
# 1. Check if local copy exists, re-copy if needed
# 2. Load last checkpoint (e.g., epoch 15)
# 3. Resume training from epoch 16 to 50
```

## Configuration Files

### Local YAML Config (`/content/facial_landmarks_68_local.yaml`)
```yaml
train: /content/processed/train
val: /content/processed/val
nc: 1
names: ['face']
kpt_shape: [68, 3]
```

### Original YAML Config (Google Drive)
```yaml
train: /content/drive/MyDrive/CV_Project_Facial_Landmarks/processed/train
val: /content/drive/MyDrive/CV_Project_Facial_Landmarks/processed/val
nc: 1
names: ['face']
kpt_shape: [68, 3]
```

## Alternative Solutions (Not Used)

### Option 1: `cache=True` (RAM caching)
- Pros: Zero code changes
- Cons: Requires 8-12 GB RAM, risk of OOM crash
- Verdict: Too risky for batch=32 on Colab T4 (15 GB total RAM)

### Option 3: `cache='disk'` (Disk caching)
- Pros: Automatic caching to `/tmp/`
- Cons: Still scans from Google Drive first time
- Verdict: Less effective than manual local copy

## Expected Results

**30-epoch baseline:**
- Pose mAP50: 57.01%
- Training time: ~2 hours

**50-epoch target:**
- Pose mAP50: 60-62% (expected)
- Training time: ~1.7 hours (with local SSD optimization)

## Recommendation

Use **Cell 8A** (local SSD copy) for:
- 20-50 epoch training
- Google Colab with Google Drive mounted
- Datasets with many small files (labels)

Use **Cell 9A** (resume) if:
- Training interrupted mid-session
- Colab session disconnected
- Need to continue from last checkpoint

## References

- Architecture analysis: `/ask` command output (2026-02-06)
- Notebook: `notebooks/phase-02-baseline-yolo11-training-REFACTORED.ipynb`
- Related docs: `docs/fix-yolo-continuation-training-slowdown.md`
