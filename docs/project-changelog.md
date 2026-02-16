# Project Changelog

## [0.2.0] - 2026-02-16

### Added
- **Voluntary Movement Protocol** (`clinical/movement_protocol.py`):
  - State machine for guided assessment: Resting -> Smile -> Eye Closure -> Frown.
  - Automatic baseline capture and progression logic.
- **Dynamic Asymmetry Metrics** (`clinical/voluntary_movement_metrics.py`):
  - Smile asymmetry (zygomatic/buccal branch).
  - Eye closure asymmetry (temporal branch).
  - Frown asymmetry (temporal branch).
  - Metrics: Left/Right elevation/closure/depression, asymmetry ratio, severity.
- **Clinical Interpreter** (`clinical/clinical_interpreter.py`):
  - Converts metrics to severity (Normal/Mild/Moderate/Severe).
  - Generates recommendations based on worst-case asymmetry.
  - Detects affected CN VII branches.
- **Enhanced Visualization** (`clinical/asymmetry_visualizer.py`):
  - Heatmap generation for asymmetry regions.
  - Real-time text overlays for protocol prompts.
  - Clinical report overlay.
- **Updated Gradio Interface** (`demo/gradio_app.py`):
  - Added "Start Assessment" and "Reset" buttons.
  - Sidebar now displays detailed metrics for each movement stage.
  - Improved error handling for model loading.

### Fixed
- **Model Loading**: Patched `torch.load` to bypass `weights_only=True` restriction in PyTorch 2.6+ for loading older YOLO models.
- **UI Structure**: Reorganized Gradio blocks for better mobile responsiveness.

### Changed
- Refactored `asymmetry_metrics.py` to support modular imports.
- Standardized file naming to snake_case (e.g., `movement_protocol.py` instead of `movement-protocol.py`) for Python import compatibility.
