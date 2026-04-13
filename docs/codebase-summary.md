# Codebase Summary

**Generated from**: repomix snapshot
**Generated on**: 2026-04-09

## 1) Project Scope

This repository implements a real-time facial asymmetry screening system for Stroke/Bell's Palsy with two delivery paths:
- Web demo: Python + Gradio
- Mobile app: Flutter + TFLite

Current runtime contract:
1. Phase 04 FPN detector is authoritative for live scoring.
2. Phase 05 temporal smoothing is optional overlay refinement only.
3. Resting asymmetry is stabilized from neutral frames before voluntary tasks begin.
4. Guided voluntary scoring switches to realtime voluntary evidence after neutral baseline lock, while validated snapshots still preserve the worst accepted guided evidence.
5. Voluntary movement scores derive an `effective_asymmetry_ratio` with a capped strength bonus, so real frontal unilateral motion is penalized harder while pose-only cases keep their normal path.

## 2) High-Level Structure

- `clinical/`: resting asymmetry, voluntary movement scoring, protocol state machine, interpreter, and temporal helpers.
- `demo/`: Gradio runtime, webcam processing, overlays, and metrics UI.
- `scripts/`: regression checks, validation helpers, and Colab deploy notebooks.
- `notebooks/`: phase notebooks and experiment history.
- `assets/`: model exports and notebook snapshots.
- `docs/`: roadmap, changelog, overview, and report-support notes.

## 3) Main Runtime Components

- `clinical/asymmetry_metrics.py`: neutral resting score, pose-aware quality gating, and context adjustments.
- `clinical/resting_assessment.py`: neutral-frame fusion and resting-score freeze logic.
- `clinical/voluntary_movement_metrics.py`: pose-compensated smile, eye closure, and frown metrics; smile activation blends elevation and lateral retraction.
- `clinical/movement_protocol.py`: guided Resting -> Smile -> Eye Closure -> Frown state machine.
- `clinical/clinical_interpreter.py`: composite severity, strength-weighted effective voluntary ratio scoring, recommendations, and branch mapping for resting plus live/accepted voluntary evidence.
- `clinical/temporal_fusion.py` and `clinical/temporal_ema.py`: optional temporal helpers.
- `demo/gradio_app.py`: webcam loop, runtime state, semantic refresh gating, and HTML metrics panels that show raw versus effective voluntary ratios.

## 4) Notebook and Validation Reality

- Phase 05 notebook flow is protocol-locked.
- Main training path keeps `enable_fpn=False`.
- Winner selection is validation-only via `metrics/mAP50(P)`.
- Final test runs once after winner selection.
- The self-contained Colab deploy notebook keeps its embedded payloads synced with the canonical runtime bundle before launch.
- Validation coverage currently includes `scripts/test_voluntary_movement_metrics.py` for pose-only immunity and genuine smile/eye-closure/frown cases, plus temporal smoother behavior and resting-score freeze logic.

## 5) Notable Repo State

- The repo contains large notebook and model artifacts.
- Temp and log files are present in the working tree and should stay out of released docs or packaging.
- Current docs should keep Phase 04 authoritative and Phase 05 overlay-only to avoid runtime drift.

## 6) Maintenance Focus

1. Keep `README.md`, roadmap, changelog, and codebase summary aligned with the current runtime contract.
2. Keep historical experiments separate from current decisions.
3. Update regression docs when runtime thresholds or validation gates change.
4. Prefer short, explicit notes for behavior changes that affect user-facing scoring.
