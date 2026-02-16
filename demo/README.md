# Real-time Facial Asymmetry Detection Demo

Mobile-friendly web application for neurological screening via AI-powered facial landmark analysis.

## Features

- ✅ Real-time webcam processing (30 FPS on GPU)
- ✅ Sunnybrook Facial Grading System scoring
- ✅ Clinical interpretation with color-coded regions
- ✅ Mobile-responsive Gradio interface
- ✅ GPU acceleration (CUDA) with CPU fallback
- ✅ Public URL deployment via Gradio sharing

## Quick Start

### Local Deployment

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place model checkpoint
# Copy Phase 05 FPN model to: assets/models/yolo11n_fpn_attention_best.pt
# (See assets/README.md for instructions)

# 3. Run demo
python demo/gradio_app.py

# 4. Open browser
# Navigate to: http://localhost:7860
```

### Google Colab Deployment

```bash
# 1. Upload project to Google Drive
# Path: MyDrive/CV_Project_Facial_Landmarks/

# 2. Open Colab notebook
# File: scripts/deploy_colab.ipynb

# 3. Run all cells
# Public URL will be generated automatically (valid 72 hours)
```

## Required Files

Before running, ensure these files exist:

```
DoAn_ComputerVision_Nhom4/
├── assets/
│   └── models/
│       └── yolo11n_fpn_attention_best.pt  ← REQUIRED (Phase 05 FPN model)
├── clinical/
│   ├── __init__.py
│   ├── asymmetry_metrics.py
│   └── asymmetry_visualizer.py
├── demo/
│   ├── __init__.py
│   └── gradio_app.py
├── requirements.txt
└── scripts/
    └── deploy_colab.ipynb
```

**Model Checkpoint**: Copy from Google Drive Phase 05 results:
- Source: `CV_Project_Facial_Landmarks/checkpoints/yolo11n_fpn_attention/weights/best.pt`
- Destination: `assets/models/yolo11n_fpn_attention_best.pt`

## Usage

### Webcam Demo

1. Allow camera access when prompted
2. Position face in frame (well-lit, centered)
3. View real-time asymmetry analysis:
   - Green circles = Symmetric regions
   - Yellow/Orange/Red = Increasing asymmetry

### Clinical Interpretation

**Sunnybrook Resting Symmetry (0-20):**
- **15-20**: Excellent symmetry (normal)
- **10-15**: Mild asymmetry (monitor)
- **5-10**: Moderate asymmetry (refer to specialist)
- **0-5**: Severe asymmetry (urgent referral)

**Total Score (0-100):**
- Derived from Sunnybrook × 5
- Higher score = better symmetry

## Performance

| Platform | FPS | Latency | Notes |
|----------|-----|---------|-------|
| Colab T4 GPU | 25-35 | 30-40ms | Recommended |
| Colab CPU | 8-12 | 80-120ms | Fallback |
| Local RTX 3060 | 40-50 | 20-25ms | Best |
| Local CPU (i7) | 10-15 | 65-100ms | Acceptable |

## Deployment Options

### 1. Local Machine (Development)
```bash
python demo/gradio_app.py
# Access: http://localhost:7860
```

### 2. Google Colab (Testing)
- Use `scripts/deploy_colab.ipynb`
- Free T4 GPU for 30 FPS
- Public URL auto-generated (72h expiry)

### 3. HuggingFace Spaces (Production)
```bash
# Create HF Space: https://huggingface.co/spaces
# Upload: demo/, clinical/, requirements.txt, model checkpoint
# Auto-deployed with permanent URL
```

### 4. Mobile App (Future)
- Export YOLO to ONNX: `model.export(format='onnx')`
- React Native + ONNX Runtime Mobile
- Or Flutter + TensorFlow Lite

## Troubleshooting

### Issue: "Model checkpoint not found"
**Solution**: Copy Phase 05 FPN model to `assets/models/yolo11n_fpn_attention_best.pt`

### Issue: "No face detected"
**Solution**: Ensure face is well-lit, centered, and minimum 80×80 pixels

### Issue: Low FPS (<10)
**Solution**:
- Verify GPU enabled: `torch.cuda.is_available()`
- Reduce webcam resolution (Settings → Camera → 640×480)
- Close other GPU applications

### Issue: Webcam not working
**Solution**:
- Browser permissions: Allow camera access
- Use Chrome/Safari (best webcam support)
- On Colab: Use Gradio public URL on mobile device

## Scientific Validation

This demo uses Phase 07 validated metrics:
- **Correlation**: 0.998 with synthetic ground truth
- **Performance**: 0.069ms asymmetry computation (29x faster than target)
- **Accuracy**: Mean Sunnybrook 15.80±3.53/20 on test set
- **Detection Rate**: 96% landmark detection success

**References**:
- Ross et al. (1996) - Sunnybrook Facial Grading System
- Phase 07 Validation Report (2026-02-15)
- Phase 05 FPN Training (YOLO11n + Attention)

## Limitations

- ⚠️ **Research Prototype**: NOT approved for clinical diagnosis
- ⚠️ **Resting Symmetry Only**: Does not assess voluntary movement or synkinesis
- ⚠️ **Single Face**: Processes one face per frame
- ⚠️ **Lighting Sensitivity**: Requires adequate illumination
- ⚠️ **Privacy**: No data stored/transmitted (local processing only)

## Next Steps

### Phase 09 (Evaluation & Documentation)
- Clinical validation with ground truth annotations
- Extended test set evaluation (>1000 images)
- Ablation studies (FPN vs baseline)
- Final presentation materials

### Future Enhancements
- Voluntary movement scoring (smile, eye closure)
- Temporal asymmetry tracking across video
- Multi-face processing
- HIPAA-compliant deployment
- Mobile app with offline capability

## License

Research prototype for educational purposes.

## Contact

For questions or collaboration:
- Project: DoAn_ComputerVision_Nhom4
- Phase: 08 (Real-time Demo)
- Date: 2026-02-15
