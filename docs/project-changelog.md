# Project Changelog

## [0.2.8] - 2026-04-09

### Fixed
- Right-side Gradio metrics panel now refreshes only on semantic score/state changes, which cuts live flicker.
- Guided protocol headlines now stay in `awaiting_voluntary_evidence` until live or accepted voluntary asymmetry evidence exists after the neutral baseline locks.
- Smile scoring now counts lateral mouth retraction as smile-like activation, so mouth-pull evidence contributes to voluntary asymmetry.
- The composite voluntary penalty curve was strengthened, so weak evidence lowers the headline score more decisively.
- Voluntary movement scoring now uses `effective_asymmetry_ratio` with a capped strength bonus, so real frontal unilateral motion is penalized harder while pose-only cases stay on the normal path.
- The Gradio voluntary metrics panel now shows raw vs effective ratios for accepted snapshots, matching the scored payload.

### Changed
- Synced `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` payloads with the current canonical runtime bundle before launch.

## [0.2.7] - 2026-04-08

### Fixed
- Pose-robust voluntary movement scoring now aligns smile, eye-closure, and frown measurements to the baseline face frame, so roll/yaw/distance drift does not fake weakness in the guided protocol.
- Movement validation thresholds now scale with `pose_context`, keeping the voluntary protocol tolerant of camera pose without weakening real asymmetry detection.

### Added
- Added `scripts/test_voluntary_movement_metrics.py` regression coverage for pose-only roll/yaw/scale cases plus genuine smile, eye-closure, and frown cases.

## [0.2.6] - 2026-04-06

### Fixed
- Live latest-only stream handling drops stale callbacks instead of queueing old frames, keeping Phase 04 authoritative for scoring while Phase 05 stays overlay-only.
- Context-aware resting-score robustness now applies capture-context thresholds and multipliers on top of stable neutral-frame gating, reducing false penalties on relaxed faces without changing the guided-movement freeze behavior.

### Changed
- Notebook payload sync keeps `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` aligned with the canonical runtime payload before launch, and keeps the demo path at `debug=False` with preflight provenance output.
- Aligned project wording with the current runtime contract: Phase 04 authoritative, Phase 05 overlay-only.

## [0.2.5] - 2026-04-05

### Fixed
- Reworked the resting-score runtime to stop false low scores on relaxed faces:
  - `clinical/asymmetry_metrics.py` now exposes explicit geometry/confidence quality signals alongside the existing tilt-robust asymmetry components.
  - Added `clinical/resting_assessment.py` to fuse only stable, high-confidence neutral frames before emitting a resting score.
  - The live Gradio runtime now holds the last stable resting score when face quality drops instead of letting a noisy frame collapse the score.
  - Retuned the resting geometry so neutral real faces are penalized less by natural eye-opening differences, brow shape drift, and horizontal mouth-width drift.
  - Resting prompts now explicitly ask the user to relax and look straight ahead, which matches the actual scoring assumptions.
- Corrected the guided protocol scoring contract in `demo/gradio_app.py`:
  - Resting score is now stabilized during the neutral phase.
  - Once the protocol leaves the neutral phase, that resting score is frozen and no longer recomputed on smile / eye-closure / frown frames.
  - Voluntary movement metrics continue to update independently against the neutral baseline.
  - Side-panel HTML now refreshes immediately on protocol/resting state transitions so the overlay prompt and metrics card are less likely to disagree in live capture.
- Fixed the self-contained Colab deploy notebook `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` so its embedded fallback files now mirror the canonical runtime instead of shipping an older aggressive-scoring path.
- Closed a packaging gap in the Colab bundle by including the runtime modules required by `clinical/__init__.py`, including `resting_assessment.py` and `temporal_ema.py`.

### Added
- Added `scripts/test_resting_assessment.py` regression coverage for:
  - high neutral score on symmetric landmarks,
  - tolerance for mild neutral eye-opening differences, natural brow shape drift, and horizontal mouth-width drift,
  - holding the last stable score on low-confidence outlier frames,
  - freezing the resting score during guided voluntary movements.

## [0.2.4] - 2026-04-04

### Changed
- Added Vietnamese report-support docs for thesis/report writing:
  - `docs/brainstoming.md` now locks the narrative, phase purposes, report-safe claims, chapter structure, and defense framing.
  - `docs/chitiet.md` now consolidates the end-to-end technical pipeline, algorithms used, asymmetry formulas, runtime contract, and phase-by-phase results.
  - Both docs keep Phase 04 as the authoritative detector and Phase 05 as experimental temporal refinement only.
- Recorded the completed rerun of `assets/phase_05_temporal_lstm_from_phase04_fpn_winner_colab.ipynb` after the small-lookahead BiLSTM revision:
  - Held-out validation frame-wise NME improved from `0.2002` to `0.1384` (`-30.86%`).
  - `frames_smoothed_better_ratio` reached `1.0`.
  - Mean absolute shift from the raw Phase 04 stream stayed low at `0.0050`.
  - Jitter did not improve (`-0.0087%`, effectively flat / slightly worse), so the jitter gate failed.
  - Promotion gate result: `promotion_recommended=false`; the new deploy bundle stayed in the run-specific Drive folder and was not promoted to canonical export paths.
- Updated project wording so the latest Phase 05 rerun is described as a buffered temporal landmark refiner / denoiser signal, not as a validated UI smoother, not as a detector replacement, and not as evidence of `mAP` improvement.
- Aligned the local Gradio runtime with the current Phase 04/Phase 05 contract:
  - Phase 04 raw landmarks remain authoritative for scoring and protocol logic.
  - Phase 05 remains overlay-only refinement in the live demo.
  - Reduced webcam backpressure by separating camera input from analyzed output and throttling per-frame UI refresh.
- Updated `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` so the self-contained Colab demo prefers copying the canonical runtime bundle from the Drive project when available, avoiding notebook/runtime drift.
- Tightened the same Colab launch flow with an explicit verify/preflight gate:
  - Cell 4 now checks file presence and the Phase 05 small-lookahead deploy contract before launch.
  - Cell 5 now hard-stops if the checkpoint contract is invalid and reports the launch provenance before opening the demo.

## [0.2.3] - 2026-04-03

### Changed
- Revised `assets/phase_05_temporal_lstm_from_phase04_fpn_winner_colab.ipynb` so Phase 05 uses a true small-lookahead BiLSTM contract instead of always predicting the window tail:
  - Added explicit delayed-frame lookahead and target-frame selection in the Phase 05 notebook.
  - Re-aligned dataset targets, raw anchors, and jitter/NME evaluation to the same delayed frame.
  - Added confidence-weighted anchor loss so high-confidence raw landmarks stay closer to the Phase 04 stream.
  - Exported lookahead metadata in deploy bundles for runtime buffering.
- Kept product positioning unchanged while the new notebook revision awaited rerun:
  - Phase 04 FPN remains the authoritative detector.
  - Phase 05 remains an optional UI smoother, not a detector replacement.
  - No new accuracy or jitter claims should be made until the revised Colab training/evaluation completes.

## [0.2.2] - 2026-04-01

### Changed
- Updated project docs to lock the current detector narrative around the Phase 04 validation winner:
  - `fpn_phase04` is the current best detector candidate by validation `metrics/mAP50(P)`.
  - Validation ranking: `fpn_phase04` (`0.6090`) > `student_phase03` (`0.5768`) > `baseline_phase04` (`0.4918`).
  - Relative gain vs baseline reference: `+0.1172` absolute `mAP50(P)` (`+23.83%`).
- Recorded Phase 05 temporal LSTM outcome as a realtime smoothing result, not an accuracy improvement:
  - Jitter reduced by `27.45%` (`0.002520` → `0.001828`).
  - Frame-wise NME worsened by `47.13%` (`0.2026` → `0.2981`).
  - Center drift remained controlled (`-1.70%`, `no_drift_pass=true`).
  - Latency remained negligible for realtime use (`0.588 ms`, `~1699 FPS`).
- Standardized wording across docs so Phase 05 temporal LSTM is treated as an optional temporal smoother on top of FPN, not a replacement detector and not a landmark-accuracy booster.

## [0.2.1] - 2026-03-30

### Changed
- Updated notebook Phase 05 protocol documentation to match current locked flow:
  - Rollback FPN khỏi main training path (`enable_fpn=False` for primary runs).
  - Adaptive Wing integration is conditional via `loss_mode` (`default` vs `adaptive_wing`).
  - Winner selection uses validation-only metric `metrics/mAP50(P)`.
  - Final test is one-shot after winner selection.
  - Post-test exploratory cells are disabled in protocol-locked flow.
- Updated `docs/project-overview-pdr.md` and `docs/development-roadmap.md` to remove outdated Phase 05 assumptions.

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
