# Phase 05v2 Implementation Guide

**File**: `notebooks/phase-05v2-temporal-integration.ipynb`
**Status**: Legacy sequential-integration guide (kept for historical reference)
**Timeline**: ~10 hours (8h training + 1h pseudo-label generation + 1h validation)

> Protocol update (2026-03-30): For current Phase 05 model-selection flow, use the protocol-locked notebook path with rules:
> - rollback FPN khỏi main training path (`enable_fpn=False`)
> - Adaptive Wing bật có điều kiện qua `loss_mode`
> - chọn winner val-only theo `metrics/mAP50(P)`
> - final test one-shot lock
> - disable các cell exploratory hậu test

---

## Quick Start (Colab)

### Prerequisites Validation

**BEFORE running**, verify Phase 04 checkpoint exists:

```python
# In Colab terminal
!ls -lh /content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/temporal_fusion_lstm_best.pt
```

**Expected output**: File size ~2-4MB

**If missing**: Run Phase 04 notebook first to train LSTM.

---

## Execution Steps

### 1. Upload Notebook (1 min)
- Open Google Colab
- Upload `notebooks/phase-05v2-temporal-integration.ipynb`
- Runtime → Change runtime type → T4 GPU

### 2. Run Setup Cells (3 min)
- Cell 1: Mount Drive
- Cell 2: Install dependencies
- Cell 3-4: Define LSTM + CBAM modules

### 3. Load Sequential Pipeline (1 min)
- **Cell 5 (CRITICAL)**: Loads Phase 03 YOLO + Phase 04 LSTM
- **Validation check**:
  ```
  ✓ Loaded YOLO11n (Phase 03): 2.8M params
  ✓ Loaded Temporal LSTM (Phase 04): 0.57M params
  🔗 Sequential pipeline ready
  ```

**If Cell 5 fails**: Phase 04 checkpoint missing → run Phase 04 first.

### 4. Create Temporal Dataset (1 min)
- Cell 6: Define temporal augmentation dataset class (for synthetic temporal sequences)
- Synthetic temporal sequences from static 300W images
- Window size: 16 frames
- **Note**: Not used in final training (kept for reference)

### 5. Configure Fine-Tuning (1 min)
- Cell 7: Insert CBAM after backbone
- Cell 8: Configure freezing (YOLO backbone + LSTM frozen, CBAM + head trainable)

### 6. Train with Temporal-Smoothed Targets (10 hours total)
- **Cell 9 (LONG RUNNING)**: 4-step training process
  - **Step 0**: Dataset preparation (~3-5 min)
    - Copies dataset from Drive to local SSD (/content/processed/)
    - Verifies images exist
  - **Step 1**: Generate temporal-smoothed pseudo-labels (~30 min)
    - Processes all train/val images through frozen LSTM
    - Saves smoothed landmarks as new training targets
  - **Step 2**: Create smoothed dataset config (~1 min)
  - **Step 3**: Train YOLO+CBAM on smoothed targets (~8 hours)
    - 30 epochs on T4 GPU
    - Checkpoints saved every 5 epochs to Drive

**Monitor progress**:
```
STEP 0: Dataset preparation
⚠️  Dataset not found on local SSD. Copying from Drive...
Expected time: ~3-5 minutes

✓ Dataset copied to local SSD (3.5 min)
✓ Found 3148 train images, 689 val images

STEP 1: Generate temporal-smoothed pseudo-labels
  Processed 100/3148 images
  Processed 200/3148 images
  ...
✓ Generated 3148 smoothed pseudo-labels
✓ Generated 689 smoothed validation labels

STEP 3: Training YOLO+CBAM on temporal-smoothed targets
Epoch 1/30: Loss = 0.XXXX
  ✓ Saved best (loss=0.XXXX)
...
```

### 7. Evaluation (30 min)
- Cell 10-17: Load best model, evaluate metrics
- **Key outputs**:
  - Asymmetry improvement (target: >Phase 05v1)
  - Latency overhead (<2ms)
  - Ablation study: v1 vs v2 comparison

---

## Expected Results

### Training Approach (Key Difference)

**Phase 05v1 (Baseline)**:
- Trains CBAM on **raw ground truth landmarks**
- CBAM learns to weight features for static landmark accuracy

**Phase 05v2 (Sequential)**:
- Generates **temporal-smoothed pseudo-labels** using frozen LSTM
- Trains CBAM on smoothed targets
- CBAM learns attention patterns that improve temporal consistency

**Scientific Rationale**:
- Training on smoothed targets teaches CBAM to focus on features that produce temporally-stable landmarks
- This creates compound benefit: attention → temporal consistency → better asymmetry detection

### Ablation Study Comparison

| Model | Asymmetry Error | Latency | Innovation Stack |
|-------|----------------|---------|------------------|
| **Phase 05v1** (baseline) | X.XXXXXX | Yms | YOLO→CBAM (2 innovations) |
| **Phase 05v2** (sequential) | **< v1** | Yms + 1.23ms | YOLO→LSTM→CBAM (3 innovations) |

**Success Criteria**:
- v2 asymmetry error < v1 error (proves compound benefit)
- Latency increase <2ms (acceptable overhead)
- Attention maps show better clinical landmark focus

---

## Troubleshooting

### Error: "No training images found"
**Solution**: Dataset not in Drive or wrong path
```bash
# Check dataset exists in Drive
!ls /content/drive/MyDrive/CV_Project_Facial_Landmarks/processed/train/images/
# Expected: Should show .jpg files

# If missing: Upload dataset to Drive first
```

### Error: "Phase 04 checkpoint not found"
**Solution**: Run Phase 04 notebook first
```bash
# Validate Phase 04 checkpoint exists
!ls /content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/temporal_fusion_lstm_best.pt
# Expected: File size ~2-4MB
```

### Error: TensorBoard import warnings
**Solution**: Already suppressed in Cell 9
- Warnings filtered automatically
- Does not affect training
- Safe to ignore

### Error: "ValueError: cannot reshape array of size 208 into shape (3)"
**Solution**: Fixed in Cell 9 - landmark format detection
```python
# The dataset uses (x, y) pairs WITHOUT visibility values
# 136 coords = 68 landmarks × 2 (x, y)
if len(coords) == 136:  # 68 × 2
    gt_landmarks = np.array(coords).reshape(68, 2)
elif len(coords) == 204:  # 68 × 3 (x, y, vis)
    gt_landmarks = np.array(coords).reshape(68, 3)[:, :2]
```
- Code now handles both formats automatically
- No user action needed

### Error: "Out of memory"
**Solution**: Reduce batch size in Cell 9
```python
# Change from:
train_loader = DataLoader(train_dataset, batch_size=8, ...)
# To:
train_loader = DataLoader(train_dataset, batch_size=4, ...)
```

### Training too slow
**Check GPU**:
```python
!nvidia-smi
```
**Expected**: T4 GPU, ~15GB VRAM

### Session timeout (Colab Pro)
**Resume training**: Phase 05v2 uses same checkpoint structure as v1
- Re-run cells 1-5 (setup)
- Modify Cell 9 to load `last.pt` and resume

---

## Post-Training Validation

### 1. Check Checkpoints Saved

```python
!ls -lh /content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/yolo11n_cbam_v2_temporal/weights/
```

**Expected output**:
```
best.pt   (11-12MB)
last.pt   (11-12MB)
```

### 2. Compare v1 vs v2

Run Cell 16 (Ablation Study) to generate comparison table.

**Expected output**:
```
============================================================
Ablation Study: Sequential Integration
============================================================
Model                  Asym Error      Latency
----------------------------------------------------
Phase 05v1 (baseline)  0.XXXXXX        8.5ms
Phase 05v2 (sequential) 0.YYYYYY       9.8ms
----------------------------------------------------
Improvement: XX.XX%
Latency overhead: 1.3ms (LSTM smoothing during inference)
============================================================
```

**If v2 error >= v1 error**: Sequential integration did NOT improve → investigate:
- LSTM checkpoint quality (verify 61% jitter reduction claim)
- Pseudo-label generation correctness
- Training convergence (check loss curves)

### 3. Visual Validation

Run Cell 12 (Attention Visualization)

**Expected**: Attention heatmaps should show CLEANER focus on clinical landmarks (eyes, mouth, brows) compared to v1.

---

## Next Steps After Training

### 1. Update Documentation

**File**: `plans/260131-2310-neurological-facial-asymmetry/plan.md`

Update architecture section:
```markdown
## 4 Technical Innovations (STACKED)
1. Knowledge Distillation: YOLO11s → YOLO11n
2. Temporal Fusion: LSTM smoothing (61% jitter reduction)
3. Spatial Attention: CBAM on temporal-smoothed landmarks ← NEW
4. Occlusion Robustness: Temporal prediction + confidence

## Sequential Pipeline
YOLO11n → Temporal LSTM → CBAM Attention → Robust landmarks
```

### 2. Create Validation Report

**File**: `plans/reports/validation-260210-phase-05v2-sequential-integration.md`

Include:
- Training metrics (loss curve)
- Ablation study results (v1 vs v2)
- Attention visualization comparison
- Latency benchmark
- Conclusion: Sequential integration improves/does not improve asymmetry detection

### 3. Proceed to Phase 06

With sequential pipeline validated, Phase 06 (Occlusion Handling) can use:
- Temporal prediction from LSTM
- Attention-weighted confidence from CBAM
- Properly stacked innovations

---

## Summary

**Phase 05v2 Status**: ✅ Ready for execution
**Estimated Time**: 10 hours (8h training + 2h setup/validation)
**Critical Dependency**: Phase 04 checkpoint (validate before running)
**Expected Outcome**: Proof of innovation stacking (v2 > v1 in asymmetry detection)

**Run this notebook in Colab** to implement sequential integration and validate compound benefits.
