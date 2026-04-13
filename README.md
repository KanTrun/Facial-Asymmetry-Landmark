# Facial Asymmetry Detection for Stroke/Bell's Palsy

A real-time computer vision system for detecting facial asymmetry, specifically designed for screening Stroke and Bell's Palsy (Cranial Nerve VII palsy). The system uses YOLOv11 for facial landmark detection and implements the Sunnybrook Facial Grading System.

## Features

- **Real-time Detection**: Works with standard webcams.
- **Resting Asymmetry**: Analyzes facial symmetry in neutral expression (Sunnybrook scoring).
- **Stable Neutral Scoring**: Fuses several high-confidence neutral frames so resting score is less jittery and less likely to over-penalize a relaxed face.
- **Voluntary Movement Protocol**: Guided protocol to assess dynamic asymmetry:
  - **Smile**: Zygomatic/Buccal branch function.
  - **Eye Closure**: Temporal branch function.
  - **Frown**: Temporal branch function.
- **Clinical Interpretation**: Provides severity grading (Normal, Mild, Moderate, Severe) and recommendations.
- **Visual Feedback**: Real-time landmarks, heatmaps, and metrics overlays.
- **Current Validation Winner**: Phase 04 FPN variant is the current pose `mAP50(P)` validation winner over the Phase 03 student and baseline continuation.
- **Optional Temporal Smoothing**: Phase 05 Temporal LSTM remains non-authoritative relative to the Phase 04 detector; the latest small-lookahead BiLSTM rerun improved held-out frame-wise NME but failed the jitter gate, so it should currently be treated as an experimental buffered temporal landmark refiner rather than a validated UI smoother.

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/facial-asymmetry-detection.git
   cd facial-asymmetry-detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Model Setup**
   Place your trained YOLOv11 model (`best.pt`) in:
   `assets/models/yolo11n_fpn_attention_best.pt`

   Current locked metrics + latest temporal rerun status:
   - Phase 04 FPN validation winner: `mAP50(P) = 0.6090`
   - Phase 03 student reference: `mAP50(P) = 0.5768`
   - Phase 04 baseline continuation: `mAP50(P) = 0.4918`
   - Locked 2026-04-01 Phase 05 Temporal LSTM result: reduces jitter (`-27.45%`) with negligible latency, but worsens frame-wise NME, so it should be treated as an optional realtime smoother.
   - 2026-04-04 small-lookahead BiLSTM rerun on held-out validation videos: frame-wise NME improved from `0.2002` to `0.1384` (`-30.86%`), `frames_smoothed_better_ratio = 1.0`, and `mean_abs_shift = 0.0050`, but jitter changed by `-0.0087%` (`0.0026661` -> `0.0026664`), so the promotion gate failed and the deploy bundle was not promoted to canonical runtime paths.
   - Current Phase 05 interpretation: experimental delayed temporal landmark refiner / denoiser with `lookahead_frames = 3`; not a validated UI smoother, not a detector replacement, and not evidence of `mAP` improvement.

## Usage

Run the Gradio web interface:

```bash
python demo/gradio_app.py
```

Open the displayed URL (e.g., `http://localhost:7860`) in your browser.

## Clinical Protocol

1. **Start Assessment**: Click the button to begin.
2. **Follow Prompts**:
   - **Resting (3s)**: Relax face, look straight ahead so the neutral resting score can stabilize.
   - **Smile (3s)**: Smile broadly showing teeth.
   - **Eye Closure (3s)**: Close both eyes tightly.
   - **Frown (3s)**: Furrow your brow.
3. **Review Results**: the resting score is frozen from the neutral phase while voluntary movement metrics are assessed separately in the sidebar.

## Project Structure

```
├── assets/                 # Models and resources
├── clinical/               # Clinical logic modules
│   ├── asymmetry_metrics.py        # Resting state metrics
│   ├── voluntary_movement_metrics.py # Dynamic metrics
│   ├── movement_protocol.py        # Assessment state machine
│   ├── clinical_interpreter.py     # Severity grading
│   └── asymmetry_visualizer.py     # Drawing tools
├── demo/                   # UI applications
│   └── gradio_app.py               # Main web app
├── docs/                   # Documentation
└── requirements.txt        # Python dependencies
```

## Disclaimer

This software is a **Research Prototype** and is **NOT** a certified medical device. It should not be used for diagnosis without clinical supervision.
