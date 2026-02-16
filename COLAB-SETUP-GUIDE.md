# Colab Deployment - Self-Contained Version

**File**: `scripts/deploy_colab_selfcontained.ipynb`

## Quick Setup

### Step 1: Upload Model to Drive
```
Source: D:\DoAn_ComputerVision_Nhom4\assets\models\yolo11n_fpn_attention_best.pt
Destination: Google Drive/CV_Project_Facial_Landmarks/checkpoints/yolo11n_fpn_attention/weights/best.pt
```

### Step 2: Open Colab Notebook
- Upload `deploy_colab_selfcontained.ipynb` to Colab
- OR copy content to new Colab notebook

### Step 3: Run All Cells
**No pasting needed! All code is embedded in the notebook.**

Just run cells sequentially:
- **Cell 1**: Mount Google Drive
- **Cell 2**: Install dependencies (ultralytics, gradio, etc.)
- **Cell 3**: Create all files (clinical/, demo/, copy model)
- **Cell 4**: Verify files created successfully
- **Cell 5**: Launch demo → Public URL appears

## Benefits

- ✅ No Drive upload (except model)
- ✅ Truly self-contained (all code embedded)
- ✅ **No manual pasting required**
- ✅ Fast setup (~2 minutes)
- ✅ Just run 5 cells sequentially

## File Locations in Colab

```
/content/demo_project/
├── clinical/
│   ├── __init__.py
│   ├── asymmetry_metrics.py
│   └── asymmetry_visualizer.py
├── demo/
│   ├── __init__.py
│   └── gradio_app.py
└── assets/models/
    └── yolo11n_fpn_attention_best.pt
```

## Troubleshooting

**"No such file" error in Cell 3**:
- Model not in Drive at expected path
- Check: `/content/drive/MyDrive/CV_Project_Facial_Landmarks/checkpoints/yolo11n_fpn_attention/weights/best.pt`
- Verify model uploaded to Drive first

**"Missing files" in Cell 4**:
- Cell 3 failed to create files
- Check Cell 3 output for errors
- Re-run Cell 3 if needed

**Import error in Cell 5**:
- Check Cell 4 shows all ✅ with file sizes >5KB
- Verify model checkpoint exists (~6MB)
- Re-run Cells 3-4 if files are 0KB

**"WeightsUnpickler error" in Cell 5**:
- PyTorch 2.6+ security feature blocking model load
- Fixed in latest notebook (uses `add_safe_globals()`)
- Re-download notebook from latest version

## Next Steps

After demo launches:
1. Copy public URL
2. Test on mobile browser
3. Allow camera permissions
4. View real-time asymmetry analysis

---

**Created**: 2026-02-15 23:24 (Updated: 2026-02-16 00:30)
**Type**: Truly self-contained Colab deployment (all code embedded, zero manual paste)

**Recent Fixes**:
- ✅ F-string escaping bug (2026-02-15 23:46)
- ✅ Cell 5 missing import (2026-02-15 23:43)
- ✅ PyTorch 2.6 weights_only security (2026-02-16 00:30)
