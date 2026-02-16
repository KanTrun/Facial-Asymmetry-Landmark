# Facial Asymmetry Detection for Stroke/Bell's Palsy

A real-time computer vision system for detecting facial asymmetry, specifically designed for screening Stroke and Bell's Palsy (Cranial Nerve VII palsy). The system uses YOLOv11 for facial landmark detection and implements the Sunnybrook Facial Grading System.

## Features

- **Real-time Detection**: Works with standard webcams.
- **Resting Asymmetry**: Analyzes facial symmetry in neutral expression (Sunnybrook scoring).
- **Voluntary Movement Protocol**: Guided protocol to assess dynamic asymmetry:
  - **Smile**: Zygomatic/Buccal branch function.
  - **Eye Closure**: Temporal branch function.
  - **Frown**: Temporal branch function.
- **Clinical Interpretation**: Provides severity grading (Normal, Mild, Moderate, Severe) and recommendations.
- **Visual Feedback**: Real-time landmarks, heatmaps, and metrics overlays.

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

## Usage

Run the Gradio web interface:

```bash
python demo/gradio_app.py
```

Open the displayed URL (e.g., `http://localhost:7860`) in your browser.

## Clinical Protocol

1. **Start Assessment**: Click the button to begin.
2. **Follow Prompts**:
   - **Resting (3s)**: Relax face, look straight ahead.
   - **Smile (3s)**: Smile broadly showing teeth.
   - **Eye Closure (3s)**: Close both eyes tightly.
   - **Frown (3s)**: Furrow your brow.
3. **Review Results**: detailed metrics and interpretation will appear in the sidebar.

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
