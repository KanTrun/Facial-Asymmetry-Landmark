# Assets Directory - Required Files for Phase 08 Demo

This directory contains model checkpoints and test files needed for the real-time demo.

## Required Files (Please place in respective folders)

### 1. Model Checkpoints (`assets/models/`)

**Phase 05 FPN Model** (Required):
- **Source**: Google Drive Phase 05 results
- **File**: `yolo11n_fpn_attention_best.pt`
- **Path in Drive**: `CV_Project_Facial_Landmarks/checkpoints/yolo11n_fpn_attention/weights/best.pt`
- **Usage**: Main landmark detection model (validated in Phase 07)
- **Size**: ~6MB (YOLO11n)

**Status**: ⏳ PENDING - Please copy from Google Drive

### 2. Test Images (`assets/test_images/`) - Optional

**Sample faces for testing**:
- **Source**: Any test images from WFLW dataset
- **Format**: JPG, PNG
- **Quantity**: 5-10 images
- **Usage**: Demo testing before webcam integration

**Status**: ⏳ OPTIONAL - For local testing only

## File Structure After Setup

```
assets/
├── README.md (this file)
├── models/
│   └── yolo11n_fpn_attention_best.pt  ← REQUIRED
└── test_images/                        ← OPTIONAL
    ├── test_001.jpg
    ├── test_002.jpg
    └── ...
```

## Validation Checklist

After placing files, verify:

```bash
# Check model file exists
ls -lh assets/models/yolo11n_fpn_attention_best.pt

# Expected output: ~6MB file
```

## Next Steps

1. Copy `best.pt` from Google Drive to `assets/models/yolo11n_fpn_attention_best.pt`
2. (Optional) Copy test images to `assets/test_images/`
3. Run demo: `python demo/gradio_app.py`

## Notes

- Model checkpoint validated in Phase 07 with Sunnybrook scores (mean 15.80±3.53/20)
- Performance: 0.069ms asymmetry computation (29x faster than target)
- Deployment: Works on CPU (slower) or GPU (recommended for 30 FPS)
