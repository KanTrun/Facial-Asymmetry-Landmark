# Development Roadmap

## Phase 1: Core Framework (Completed)
- [x] Initial Repository Setup
- [x] Dependency Management
- [x] Basic Project Structure
- [x] YOLOv11 Model Integration

## Phase 2: Asymmetry Metrics (Completed)
- [x] Resting State Analysis (Sunnybrook)
- [x] Eye Asymmetry Calculation
- [x] Mouth Asymmetry Calculation
- [x] Brow Asymmetry Calculation

## Phase 3: Voluntary Movement Protocol (Completed)
- [x] Movement State Machine (`movement_protocol.py`)
- [x] Dynamic Asymmetry Logic (`voluntary_movement_metrics.py`)
- [x] Clinical Grading Logic (`clinical_interpreter.py`)
- [x] Visual Feedback & Heatmaps (`asymmetry_visualizer.py`)

## Phase 4: UI Development (Completed)
- [x] Gradio Web Interface (`gradio_app.py`)
- [x] Real-time Webcam Stream
- [x] Interactive Start/Reset Buttons
- [x] Detailed HTML Reporting Sidebar
- [x] Guided-asymmetry UI polish (2026-04-09):
  - Right-side metrics panel refreshes only on semantic score/state changes.
  - Headline stays in an awaiting-voluntary-evidence state until live or accepted voluntary evidence exists after baseline lock.
  - Smile evidence now includes lateral mouth retraction activation.
- [x] Live latest-only stream handling + runtime contract sync (2026-04-06):
  - Gradio live scoring stays on raw Phase 04 landmarks.
  - Phase 05 remains optional overlay refinement only.
  - Webcam input drops stale callbacks under load instead of queueing old frames, which keeps live capture responsive.
- [x] Context-aware resting-score robustness + protocol freeze (2026-04-06):
  - Live resting score now fuses stable high-confidence neutral frames and applies capture-context adjustments before publishing.
  - Low-quality / low-confidence frames hold the last stable resting score instead of forcing abrupt score drops.
  - Guided protocol still freezes the neutral resting score once the user starts smile / eye-closure / frown tasks.
- [x] Neutral-score geometry retuned for real faces (2026-04-06):
  - Eye asymmetry no longer explodes on small natural eyelid-opening differences.
  - Brow and mouth resting metrics are now less sensitive to horizontal shape drift and perspective-only width changes.
  - Neutral prompt and live sidebar refresh now better match the actual scoring contract.

## Phase 5: Validation & Testing (Ongoing)
- [x] Phase 05 protocol lock for notebook execution (2026-03-30):
  - Rollback FPN khỏi main training path
  - Adaptive Wing tích hợp có điều kiện (`loss_mode`)
  - Winner selection val-only theo `metrics/mAP50(P)`
  - Final test one-shot lock
  - Disable các cell exploratory hậu test
- [x] Phase 04 detector comparison locked (2026-04-01):
  - `fpn_phase04` is the current validation winner by `metrics/mAP50(P)` = `0.6090`
  - `student_phase03` = `0.5768`
  - `baseline_phase04` = `0.4918`
  - FPN gain vs baseline reference = `+0.1172` absolute (`+23.83%`)
- [x] Phase 05 temporal smoothing evaluation locked (2026-04-01):
  - Temporal LSTM reduced jitter by `27.45%`
  - Temporal LSTM worsened frame-wise NME by `47.13%`
  - No severe center drift detected (`no_drift_pass=true`)
  - Current interpretation: keep LSTM only as an optional realtime smoothing layer on top of FPN
- [x] Phase 05 small-lookahead BiLSTM notebook revision implemented (2026-04-03):
  - Training/evaluation now target a delayed frame via explicit lookahead and target-frame selection
  - Confidence-weighted anchor loss keeps high-confidence raw landmarks tighter to the Phase 04 stream
  - Deploy bundle now exports lookahead metadata for runtime buffering
- [x] Phase 05 small-lookahead BiLSTM rerun evaluated (2026-04-04):
  - Held-out validation frame-wise NME improved from `0.2002` to `0.1384` (`-30.86%`)
  - `frames_smoothed_better_ratio = 1.0`
  - `mean_abs_shift = 0.0050`, so the refined stream stayed close to the raw Phase 04 landmarks
  - Jitter changed by `-0.0087%` (`0.0026661` -> `0.0026664`), so the rerun failed the jitter gate
  - Current interpretation: promising delayed temporal landmark refiner / denoiser signal, but not a validated UI smoother and not eligible for canonical promotion
- [x] Phase 05 Colab launch preflight tightened (2026-04-04):
  - Cell 4 verifies file presence and the small-lookahead deploy contract before launch
  - Cell 5 hard-stops on contract mismatch and prints canonical-vs-fallback provenance before opening the demo
- [x] Resting-score regression checks added (2026-04-05):
  - Neutral symmetric landmark case stays near full score
  - Mild relaxed-face geometry drift no longer causes a severe false positive
  - Low-confidence outlier frame holds the previous stable score
  - Guided voluntary movement frame keeps the resting score frozen
- [x] Notebook payload sync + lower-debug launch guard (2026-04-06):
  - `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` now syncs the canonical runtime bundle when it is available.
  - Cell 4 and Cell 5 verify the small-lookahead Phase 05 deploy contract before launch.
  - Notebook launch stays `debug=False` and prints canonical-vs-fallback provenance to avoid silent runtime drift.
- [x] Pose-robust voluntary movement regressions added (2026-04-08):
  - Roll / yaw / scale-only cases no longer trigger smile, eye-closure, or frown scores.
  - Protocol validation thresholds now adapt to `pose_context` instead of raw screen drift.
- [x] Deploy notebook payload sync (2026-04-09):
  - `scripts/deploy_colab_selfcontained_v2_lstm.ipynb` now mirrors the canonical runtime payload bundle before launch.
- [x] Voluntary asymmetry scoring retune (2026-04-09):
  - `effective_asymmetry_ratio` adds a capped strength bonus for real unilateral motion, so frontal asymmetry is penalized harder.
  - Pose-only roll/yaw/scale cases still stay normal because the bonus is not applied to symmetric or weak motion.
  - The Gradio sidebar shows raw vs effective ratios, and the Colab notebook payload sync still refreshes the canonical runtime bundle before launch.
- [ ] Unit Tests for Metrics
- [ ] Integration Testing
- [ ] Clinical Validation Study (Simulated)

## Phase 6: Documentation (In Progress)
- [x] README.md
- [x] Vietnamese report-support docs (`docs/brainstoming.md`, `docs/chitiet.md`)
- [x] Runtime docs refreshed for the latest guided-asymmetry fixes (`docs/project-changelog.md`, `docs/codebase-summary.md`)
- [ ] API Documentation
- [ ] User Manual
