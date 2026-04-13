"""
Real-time Gradio demo for facial asymmetry screening.

Runtime contract:
- Phase 04 FPN is the authoritative landmark detector and scoring source.
- Phase 05 temporal smoothing is optional and affects overlay rendering only.
- Resting score is stabilized on aligned raw neutral frames and frozen during guided movements.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from clinical.asymmetry_metrics import AsymmetryAnalyzer
from clinical.clinical_interpreter import ClinicalInterpreter
from clinical.resting_assessment import RestingAssessmentTracker
from clinical.asymmetry_visualizer import AsymmetryVisualizer
from clinical.movement_protocol import MovementProtocol
from clinical.temporal_fusion import TemporalSmoother
from clinical.voluntary_movement_metrics import VoluntaryMovementAnalyzer


PHASE04_MODEL_PATH = Path(__file__).parent.parent / "assets" / "models" / "yolo11n_fpn_attention_best.pt"
PHASE05_MODEL_PATH = Path(__file__).parent.parent / "assets" / "models" / "temporal_fusion_lstm_best.pt"

MAX_FRAME_WIDTH = 512
GPU_INFERENCE_IMGSZ = 448
CPU_INFERENCE_IMGSZ = 320
MODEL_CONF_THRESHOLD = 0.20
STREAM_EVERY_SEC = 0.10 if torch.cuda.is_available() else 0.12
MAX_MISSED_FACE_STREAK = 5
ENABLE_REALTIME_PHASE05_OVERLAY = os.environ.get("ENABLE_PHASE05_OVERLAY", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

DEFAULT_METRICS_HTML = (
    "<div style='padding:16px;background:#f5f5f5;border-radius:10px;'>"
    "<p style='margin:0;color:#666;'>Waiting for camera...</p></div>"
)
model = None
model_device_label = "CPU"
smoother_device = "cpu"
SESSION_RUNTIMES: dict[str, dict[str, object]] = {}


def _session_key(request: gr.Request | None = None) -> str:
    if request is not None and getattr(request, "session_hash", None):
        return str(request.session_hash)
    return "__default__"


def _build_runtime_state() -> dict[str, object]:
    analyzer = AsymmetryAnalyzer()
    analyzer.debug = False
    clinical_interpreter = ClinicalInterpreter()
    visualizer = AsymmetryVisualizer(analyzer)
    resting_tracker = RestingAssessmentTracker(analyzer)
    protocol = MovementProtocol(hold_duration=3.0, transition_duration=2.0)
    movement_analyzer = VoluntaryMovementAnalyzer()

    if ENABLE_REALTIME_PHASE05_OVERLAY and PHASE05_MODEL_PATH.exists():
        try:
            temporal_smoother = TemporalSmoother(
                checkpoint_path=str(PHASE05_MODEL_PATH),
                window_size=16,
                min_warmup=8,
                device=smoother_device,
            )
        except Exception:
            temporal_smoother = None
    else:
        temporal_smoother = None

    delay_buffer_size = max(
        1, (temporal_smoother.output_delay_frames if temporal_smoother is not None else 0) + 1
    )

    return {
        "analyzer": analyzer,
        "clinical_interpreter": clinical_interpreter,
        "visualizer": visualizer,
        "protocol": protocol,
        "movement_analyzer": movement_analyzer,
        "temporal_smoother": temporal_smoother,
        "resting_tracker": resting_tracker,
        "fps_history": [],
        "frame_buffer": deque(maxlen=delay_buffer_size),
        "raw_landmark_buffer": deque(maxlen=delay_buffer_size),
        "confidence_buffer": deque(maxlen=delay_buffer_size),
        "timestamp_buffer": deque(maxlen=delay_buffer_size),
        "protocol_running": False,
        "voluntary_metrics": {},
        "protocol_resting_metrics": None,
        "missed_face_streak": 0,
        "last_output_frame": None,
        "last_metrics_html": DEFAULT_METRICS_HTML,
        "last_metrics_signature": None,
        "frame_processing_active": False,
    }


def _get_runtime(request: gr.Request | None = None) -> dict[str, object]:
    if model is None:
        status = load_models()
        if status.startswith("Error"):
            raise RuntimeError(status)

    session_key = _session_key(request)
    runtime = SESSION_RUNTIMES.get(session_key)
    if runtime is None:
        runtime = _build_runtime_state()
        SESSION_RUNTIMES[session_key] = runtime
    return runtime


def _peek_runtime(request: gr.Request | None = None) -> dict[str, object] | None:
    return SESSION_RUNTIMES.get(_session_key(request))


def _cleanup_runtime(request: gr.Request | None = None) -> None:
    SESSION_RUNTIMES.pop(_session_key(request), None)


def _reset_temporal_state(runtime, reset_smoother=True, reset_resting=False):
    """Clear runtime state for temporal overlays and neutral resting fusion."""
    runtime["missed_face_streak"] = 0
    runtime["last_metrics_signature"] = None
    runtime["last_output_frame"] = None
    runtime["last_metrics_html"] = DEFAULT_METRICS_HTML

    temporal_smoother = runtime["temporal_smoother"]
    if reset_smoother and temporal_smoother is not None:
        temporal_smoother.reset()

    if reset_resting:
        runtime["protocol_resting_metrics"] = None
        runtime["resting_tracker"].reset()

    runtime["frame_buffer"].clear()
    runtime["raw_landmark_buffer"].clear()
    runtime["confidence_buffer"].clear()
    runtime["timestamp_buffer"].clear()


def _resize_runtime_frame(frame_rgb):
    """Keep webcam processing bounded so Gradio does not backlog on large frames."""
    height, width = frame_rgb.shape[:2]
    if width <= MAX_FRAME_WIDTH:
        return frame_rgb

    scale = MAX_FRAME_WIDTH / float(width)
    resized_width = int(width * scale)
    resized_height = int(height * scale)
    return cv2.resize(frame_rgb, (resized_width, resized_height), interpolation=cv2.INTER_AREA)


def _inference_imgsz():
    return GPU_INFERENCE_IMGSZ if torch.cuda.is_available() else CPU_INFERENCE_IMGSZ


def _to_pixels(landmarks_norm, width, height):
    landmarks_pixels = np.asarray(landmarks_norm, dtype=np.float32).copy()
    landmarks_pixels[:, 0] *= width
    landmarks_pixels[:, 1] *= height
    return landmarks_pixels


def _cache_response(runtime, frame_rgb, metrics_html=None):
    runtime["last_output_frame"] = None if frame_rgb is None else frame_rgb.copy()
    if metrics_html is not None:
        runtime["last_metrics_html"] = metrics_html


def _get_cached_response(runtime, fallback_frame=None):
    if runtime["last_output_frame"] is not None:
        return runtime["last_output_frame"].copy(), runtime["last_metrics_html"]
    return fallback_frame, runtime["last_metrics_html"]


def _skip_response():
    return gr.skip(), gr.skip()


def _resolve_resting_display_metrics(runtime, resting_metrics, protocol_status):
    """Freeze resting metrics once the guided protocol leaves the neutral phase."""
    if not runtime["protocol_running"]:
        runtime["protocol_resting_metrics"] = None
        return resting_metrics

    protocol_state = protocol_status["state"] if protocol_status is not None else "idle"
    if protocol_state == "resting":
        if resting_metrics.get("resting_ready"):
            runtime["protocol_resting_metrics"] = dict(resting_metrics)
        return resting_metrics

    if runtime["protocol_resting_metrics"] is None:
        runtime["protocol_resting_metrics"] = runtime["resting_tracker"].snapshot()
        if runtime["protocol_resting_metrics"] is None:
            return _build_unavailable_resting_metrics(runtime, resting_metrics)

    frozen_metrics = dict(runtime["protocol_resting_metrics"])
    frozen_metrics["resting_state"] = "frozen"
    frozen_metrics["resting_ready"] = runtime["protocol_resting_metrics"].get("resting_ready", False)
    frozen_metrics["display_score_ready"] = runtime["protocol_resting_metrics"].get("display_score_ready", False)
    frozen_metrics["resting_samples"] = runtime["protocol_resting_metrics"].get("resting_samples", 0)
    frozen_metrics["resting_frame_accepted"] = False
    frozen_metrics["resting_hold_reason"] = "guided voluntary movement"
    frozen_metrics["resting_message"] = (
        "Resting score frozen from neutral phase during guided movements"
    )
    frozen_metrics["resting_shift_norm"] = resting_metrics.get("resting_shift_norm", 0.0)
    return frozen_metrics


def _build_unavailable_resting_metrics(runtime, resting_metrics):
    """Return a hidden-score placeholder instead of a fake perfect resting score."""
    fallback = dict(resting_metrics or runtime["analyzer"]._zero_score())
    fallback["sunnybrook_resting"] = 0.0
    fallback["total_score"] = 0.0
    fallback["display_score_ready"] = False
    fallback["resting_ready"] = False
    fallback["resting_state"] = "warming_up"
    fallback["resting_samples"] = 0
    fallback["resting_required_samples"] = runtime["resting_tracker"].min_ready_frames
    fallback["resting_frame_accepted"] = False
    fallback["resting_hold_reason"] = "neutral baseline unavailable"
    fallback["resting_message"] = "Neutral resting baseline unavailable"
    return fallback


def _compute_voluntary_metrics(movement_name, movement_analyzer, baseline_landmarks, current_landmarks):
    """Route the active guided movement to its pose-robust asymmetry metric."""
    if movement_name == "smile":
        return movement_analyzer.compute_smile_asymmetry(baseline_landmarks, current_landmarks)
    if movement_name == "eye_closure":
        return movement_analyzer.compute_eye_closure_asymmetry(baseline_landmarks, current_landmarks)
    if movement_name == "frown":
        return movement_analyzer.compute_frown_asymmetry(baseline_landmarks, current_landmarks)
    return None


def _should_replace_snapshot(existing_metrics, candidate_metrics, movement_name, clinical_interpreter=None):
    """Keep the worst validated asymmetry snapshot for each voluntary movement."""
    severity_order = {"normal": 0, "mild": 1, "moderate": 2, "severe": 3}

    if existing_metrics is None:
        return True

    ranked_existing = dict(existing_metrics)
    ranked_candidate = dict(candidate_metrics)
    if clinical_interpreter is not None:
        ranked_existing = clinical_interpreter.score_movement_metrics(movement_name, ranked_existing)
        ranked_candidate = clinical_interpreter.score_movement_metrics(movement_name, ranked_candidate)

    existing_severity = severity_order.get(str(ranked_existing.get("severity", "normal")).lower(), 0)
    candidate_severity = severity_order.get(str(ranked_candidate.get("severity", "normal")).lower(), 0)
    if candidate_severity != existing_severity:
        return candidate_severity > existing_severity

    existing_ratio = float(ranked_existing.get("effective_asymmetry_ratio", ranked_existing.get("asymmetry_ratio", 0.0)))
    candidate_ratio = float(ranked_candidate.get("effective_asymmetry_ratio", ranked_candidate.get("asymmetry_ratio", 0.0)))
    if abs(candidate_ratio - existing_ratio) > 1e-6:
        return candidate_ratio > existing_ratio

    return float(candidate_metrics.get("pose_stability", 0.0)) >= float(
        existing_metrics.get("pose_stability", 0.0)
    )


def _capture_validated_snapshot(
    voluntary_metrics,
    movement_name,
    movement_metrics,
    movement_detected,
    clinical_interpreter=None,
):
    """Store only validated hold-window evidence so the headline score stays stable."""
    if not movement_detected or movement_metrics is None:
        return

    accepted_snapshot = dict(movement_metrics)
    accepted_snapshot["accepted_snapshot"] = True
    existing_snapshot = voluntary_metrics.get(movement_name)
    if _should_replace_snapshot(existing_snapshot, accepted_snapshot, movement_name, clinical_interpreter):
        voluntary_metrics[movement_name] = accepted_snapshot


def _collect_live_voluntary_metrics(movement_analyzer, baseline_landmarks, current_landmarks):
    """Measure realtime voluntary asymmetry on every frame once baseline is ready."""
    live_metrics = {}
    for movement_name in ("smile", "eye_closure", "frown"):
        movement_metrics = _compute_voluntary_metrics(
            movement_name,
            movement_analyzer,
            baseline_landmarks,
            current_landmarks,
        )
        if movement_metrics is None:
            continue
        if str(movement_metrics.get("severity", "normal")).lower() == "normal":
            continue
        live_snapshot = dict(movement_metrics)
        live_snapshot["live_snapshot"] = True
        live_metrics[movement_name] = live_snapshot
    return live_metrics


def _merge_display_voluntary_metrics(accepted_metrics, live_metrics, clinical_interpreter=None):
    """Use the worst of accepted protocol evidence and current live asymmetry."""
    merged_metrics = {}
    for movement_name in ("smile", "eye_closure", "frown"):
        accepted_snapshot = accepted_metrics.get(movement_name)
        live_snapshot = live_metrics.get(movement_name)
        if accepted_snapshot is None and live_snapshot is None:
            continue
        if accepted_snapshot is None:
            merged_metrics[movement_name] = dict(live_snapshot)
            continue
        if live_snapshot is None:
            merged_metrics[movement_name] = dict(accepted_snapshot)
            continue
        if _should_replace_snapshot(accepted_snapshot, live_snapshot, movement_name, clinical_interpreter):
            merged_metrics[movement_name] = dict(live_snapshot)
        else:
            merged_metrics[movement_name] = dict(accepted_snapshot)
    return merged_metrics


def _decorate_display_metrics(runtime, resting_metrics, voluntary_metrics):
    """Attach composite headline fields without mutating neutral resting submetrics."""
    display_metrics = dict(resting_metrics)
    score_ready = bool(resting_metrics.get("display_score_ready", resting_metrics.get("resting_ready", True)))
    if not score_ready:
        return display_metrics

    assessment = runtime["clinical_interpreter"].interpret_assessment(
        resting_metrics,
        voluntary_metrics,
    )
    display_metrics.update(
        {
            "display_total_score": assessment["overall_score_100"],
            "display_resting_score": assessment["resting_score_100"],
            "display_voluntary_score": assessment["voluntary_score_100"],
            "display_overall_severity": assessment["overall_severity"],
            "display_severity": assessment["severity"],
            "display_severity_vi": assessment["severity_vi"],
            "display_recommendation": assessment["recommendation"],
            "display_recommendation_vi": assessment["recommendation_vi"],
            "display_color": assessment["color"],
            "display_worst_movement": assessment["worst_movement"],
            "display_assessment_mode": assessment["assessment_mode"],
            "display_movement_scores": assessment["movement_scores"],
            "display_scored_voluntary_metrics": assessment["scored_voluntary_metrics"],
            "display_confidence": assessment["confidence"],
            "display_details": assessment["details"],
        }
    )
    return display_metrics


def _apply_protocol_display_state(metrics, protocol_status, voluntary_metrics):
    """Avoid misleading perfect scores while guided voluntary evidence is still pending."""
    if protocol_status is None:
        return metrics

    score_ready = bool(metrics.get("display_score_ready", metrics.get("resting_ready", True)))
    protocol_state = protocol_status.get("state", "idle")
    if (
        score_ready
        and protocol_state in {"transition", "smile", "eye_closure", "frown", "complete"}
        and not voluntary_metrics
    ):
        display_metrics = dict(metrics)
        display_metrics["display_assessment_mode"] = "awaiting_voluntary_evidence"
        display_metrics["display_pending_state"] = protocol_state
        return display_metrics

    return metrics


def _build_metrics_signature(protocol_status, metrics, voluntary_metrics):
    """Refresh the right panel only when the displayed meaning actually changes."""
    voluntary_signature = []
    for movement_name in ("smile", "eye_closure", "frown"):
        movement_metrics = voluntary_metrics.get(movement_name)
        if not movement_metrics:
            continue
        voluntary_signature.append(
            (
                movement_name,
                movement_metrics.get("severity", "normal"),
                round(float(movement_metrics.get("asymmetry_ratio", 0.0)), 3),
                movement_metrics.get("affected_side", "symmetric"),
            )
        )

    return (
        protocol_status["state"] if protocol_status is not None else "idle",
        protocol_status["prompt"] if protocol_status is not None else "",
        metrics.get("resting_state", ""),
        bool(metrics.get("display_score_ready", metrics.get("resting_ready", True))),
        metrics.get("resting_message", ""),
        round(float(metrics.get("display_total_score", metrics.get("total_score", 0.0))), 1),
        round(float(metrics.get("display_resting_score", metrics.get("total_score", 0.0))), 1),
        round(float(metrics.get("display_voluntary_score", 100.0)), 1),
        metrics.get("display_overall_severity", ""),
        metrics.get("display_worst_movement", ""),
        metrics.get("display_assessment_mode", "resting_only"),
        tuple(voluntary_signature),
    )


def load_models():
    """Load the shared Phase 04 detector and report live overlay availability."""
    global model, model_device_label, smoother_device

    try:
        from ultralytics import YOLO
    except Exception as error:
        return f"Error importing Ultralytics: {error}"

    if not PHASE04_MODEL_PATH.exists():
        return (
            f"Error: missing Phase 04 checkpoint at {PHASE04_MODEL_PATH}. "
            "Place the validation-winning FPN weights in assets/models/."
        )

    original_torch_load = torch.load

    def _patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    try:
        torch.load = _patched_torch_load
        model = YOLO(str(PHASE04_MODEL_PATH))
    except Exception as error:
        return f"Error loading Phase 04 model: {error}"
    finally:
        torch.load = original_torch_load

    model.model.eval()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        model.model = model.model.cuda()
        model_device_label = "GPU (CUDA)"
        smoother_device = "cuda"
    else:
        model_device_label = "CPU"
        smoother_device = "cpu"

    cv2.setUseOptimized(True)

    if ENABLE_REALTIME_PHASE05_OVERLAY and PHASE05_MODEL_PATH.exists():
        try:
            preview_smoother = TemporalSmoother(
                checkpoint_path=str(PHASE05_MODEL_PATH),
                window_size=16,
                min_warmup=8,
                device=smoother_device,
            )
            smoother_status = (
                f"Phase 05 overlay ready (delay={preview_smoother.output_delay_frames}f)"
            )
        except Exception as error:
            smoother_status = f"Phase 05 disabled: {error}"
    elif PHASE05_MODEL_PATH.exists():
        smoother_status = "Phase 05 overlay disabled in live mode to reduce latency"
    else:
        smoother_status = "Phase 05 checkpoint not found; raw overlay only"

    return f"Loaded on {model_device_label} | {smoother_status}"


def process_frame(frame, request: gr.Request | None = None):
    """Process one webcam frame and return the rendered overlay plus metrics HTML."""
    runtime = _peek_runtime(request)
    if frame is None:
        if runtime is None:
            return None, DEFAULT_METRICS_HTML
        return _get_cached_response(runtime, None)

    try:
        runtime = _get_runtime(request)
    except RuntimeError as error:
        error_html = (
            "<div style='padding:16px;background:#f8d7da;border-radius:10px;color:#842029;'>"
            f"{error}"
            "</div>"
        )
        return frame, error_html

    if runtime["frame_processing_active"]:
        return _skip_response()
    runtime["frame_processing_active"] = True

    try:
        analyzer = runtime["analyzer"]
        visualizer = runtime["visualizer"]
        protocol = runtime["protocol"]
        movement_analyzer = runtime["movement_analyzer"]
        temporal_smoother = runtime["temporal_smoother"]
        resting_tracker = runtime["resting_tracker"]
        frame_buffer = runtime["frame_buffer"]
        raw_landmark_buffer = runtime["raw_landmark_buffer"]
        confidence_buffer = runtime["confidence_buffer"]
        timestamp_buffer = runtime["timestamp_buffer"]

        start_time = time.perf_counter()
        frame_timestamp = time.time()
        frame_rgb = _resize_runtime_frame(frame)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        height, width = frame_bgr.shape[:2]
        overlay_delay_frames = temporal_smoother.output_delay_frames if temporal_smoother is not None else 0
        use_delayed_overlay = temporal_smoother is not None and overlay_delay_frames > 0

        with torch.no_grad():
            results = model(
                frame_bgr,
                verbose=False,
                imgsz=_inference_imgsz(),
                conf=MODEL_CONF_THRESHOLD,
                max_det=1,
            )

        if (
            len(results) == 0
            or results[0].keypoints is None
            or results[0].keypoints.xyn is None
            or len(results[0].keypoints.xyn) == 0
        ):
            runtime["missed_face_streak"] += 1
            if runtime["last_output_frame"] is not None and runtime["missed_face_streak"] <= MAX_MISSED_FACE_STREAK:
                return _skip_response()

            _reset_temporal_state(
                runtime,
                reset_smoother=True,
                reset_resting=not runtime["protocol_running"],
            )
            no_face_html = (
                "<div style='padding:16px;background:#fff3cd;border-radius:10px;color:#664d03;'>"
                "No face detected. Please face the camera directly."
                "</div>"
            )
            _cache_response(runtime, frame_rgb, no_face_html)
            return frame_rgb, no_face_html

        runtime["missed_face_streak"] = 0

        keypoints = results[0].keypoints
        raw_landmarks_norm = keypoints.xyn.cpu().numpy()[0].astype(np.float32)
        if raw_landmarks_norm.shape != (68, 2):
            return _skip_response()

        if getattr(keypoints, "conf", None) is not None:
            confidences = keypoints.conf.cpu().numpy()[0].astype(np.float32)
        else:
            confidences = np.ones(68, dtype=np.float32)

        if use_delayed_overlay:
            frame_buffer.append(frame_bgr.copy())
            raw_landmark_buffer.append(raw_landmarks_norm.copy())
            confidence_buffer.append(confidences.copy())
            timestamp_buffer.append(frame_timestamp)

        if temporal_smoother is not None:
            overlay_landmarks_norm = temporal_smoother.smooth(raw_landmarks_norm, confidences)

            if temporal_smoother.is_warmed_up and use_delayed_overlay and len(frame_buffer) > overlay_delay_frames:
                vis_source_frame = frame_buffer[-1 - overlay_delay_frames]
                scoring_landmarks_norm = raw_landmark_buffer[-1 - overlay_delay_frames]
                display_confidences = confidence_buffer[-1 - overlay_delay_frames]
                scoring_timestamp = timestamp_buffer[-1 - overlay_delay_frames]
                smooth_label = f"Phase 05 overlay ({overlay_delay_frames}f delay)"
            else:
                vis_source_frame = frame_bgr
                scoring_landmarks_norm = raw_landmarks_norm
                display_confidences = confidences
                scoring_timestamp = frame_timestamp
                smooth_label = (
                    "Phase 05 overlay"
                    if temporal_smoother.is_warmed_up
                    else f"Phase 05 warmup {temporal_smoother.buffer_fill * 100:.0f}%"
                )
        else:
            overlay_landmarks_norm = raw_landmarks_norm
            vis_source_frame = frame_bgr
            scoring_landmarks_norm = raw_landmarks_norm
            display_confidences = confidences
            scoring_timestamp = frame_timestamp
            smooth_label = "Raw Phase 04 overlay"

        overlay_landmarks_pixels = _to_pixels(overlay_landmarks_norm, width, height)
        scoring_landmarks_pixels = _to_pixels(scoring_landmarks_norm, width, height)

        protocol_status = None
        allow_resting_update = not runtime["protocol_running"]
        if runtime["protocol_running"]:
            allow_resting_update = protocol.current_state.value == "resting"

        live_resting_metrics = resting_tracker.update(
            scoring_landmarks_pixels,
            confidences=display_confidences,
            allow_update=allow_resting_update,
            frame_shape=frame_rgb.shape[:2],
        )

        baseline = None
        if runtime["protocol_running"]:
            protocol_status = protocol.update(
                scoring_timestamp,
                scoring_landmarks_pixels,
                baseline_ready=live_resting_metrics["resting_ready"],
                capture_baseline=bool(live_resting_metrics.get("resting_frame_accepted")),
            )
            if protocol_status["state"] == "resting" and not live_resting_metrics.get("resting_ready"):
                protocol_status = dict(protocol_status)
                protocol_status["prompt"] = live_resting_metrics.get("resting_message", protocol_status["prompt"])

            baseline = protocol.get_baseline_landmarks()
            if baseline is not None and protocol_status["state"] in {"smile", "eye_closure", "frown"}:
                movement_name = protocol_status["state"]
                movement_metrics = _compute_voluntary_metrics(
                    movement_name,
                    movement_analyzer,
                    baseline,
                    scoring_landmarks_pixels,
                )
                _capture_validated_snapshot(
                    runtime["voluntary_metrics"],
                    movement_name,
                    movement_metrics,
                    protocol_status["movement_detected"],
                    runtime["clinical_interpreter"],
                )
        else:
            baseline = protocol.get_baseline_landmarks()

        display_voluntary_metrics = {}
        if baseline is not None:
            display_voluntary_metrics = _merge_display_voluntary_metrics(
                runtime["voluntary_metrics"],
                _collect_live_voluntary_metrics(
                    movement_analyzer,
                    baseline,
                    scoring_landmarks_pixels,
                ),
                runtime["clinical_interpreter"],
            )
        elif runtime["voluntary_metrics"]:
            display_voluntary_metrics = {
                movement_name: dict(movement_metrics)
                for movement_name, movement_metrics in runtime["voluntary_metrics"].items()
            }

        metrics = _apply_protocol_display_state(
            _decorate_display_metrics(
                runtime,
                _resolve_resting_display_metrics(runtime, live_resting_metrics, protocol_status),
                display_voluntary_metrics,
            ),
            protocol_status,
            display_voluntary_metrics,
        )

        debug_parts = []
        if metrics.get("resting_state") != "stable":
            debug_parts.append(metrics.get("resting_message", ""))
        if analyzer.debug:
            debug_parts.append(analyzer.get_debug_string())
        debug_text = " | ".join(part for part in debug_parts if part)

        vis_frame = visualizer.create_full_visualization(
            vis_source_frame,
            overlay_landmarks_pixels,
            metrics,
            confidences=display_confidences,
            smooth_label=smooth_label,
            debug_text=debug_text,
            compact_mode=True,
            show_heatmap=False,
            show_report=False,
        )

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        runtime["fps_history"].append(1.0 / elapsed)
        if len(runtime["fps_history"]) > 30:
            runtime["fps_history"].pop(0)
        avg_fps = float(np.mean(runtime["fps_history"])) if runtime["fps_history"] else 0.0

        cv2.putText(
            vis_frame,
            f"FPS: {avg_fps:.1f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        vis_frame_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

        metrics_signature = _build_metrics_signature(
            protocol_status,
            metrics,
            display_voluntary_metrics,
        )
        if not runtime["last_metrics_html"] or metrics_signature != runtime["last_metrics_signature"]:
            runtime["last_metrics_signature"] = metrics_signature
            last_html = generate_metrics_html(
                metrics,
                display_voluntary_metrics,
                protocol_status,
                avg_fps,
                smooth_label,
                analyzer,
            )
            html_output = last_html
        else:
            last_html = runtime["last_metrics_html"]
            html_output = gr.skip()

        _cache_response(runtime, vis_frame_rgb, last_html)
        return vis_frame_rgb, html_output

    except Exception as error:
        error_html = (
            "<div style='padding:16px;background:#f8d7da;border-radius:10px;color:#842029;'>"
            f"Runtime error: {error}"
            "</div>"
        )
        if runtime["last_output_frame"] is not None:
            return runtime["last_output_frame"].copy(), error_html
        return frame, error_html
    finally:
        runtime["frame_processing_active"] = False


def generate_metrics_html(resting_metrics, voluntary_metrics, protocol_status, avg_fps, smooth_label, analyzer=None):
    """Generate a bounded-cost HTML summary for the side panel."""
    resting_status = resting_metrics.get("resting_message", "Neutral score stable")
    confidence_overall = resting_metrics.get("confidence_overall", 0.0)
    confidence_critical = resting_metrics.get("confidence_critical", 0.0)
    score_ready = bool(resting_metrics.get("display_score_ready", resting_metrics.get("resting_ready", True)))
    capture_context = str(resting_metrics.get("capture_context", "frontal-good")).replace("-", " ")
    adjustment_active = bool(resting_metrics.get("score_adjustment_active", False))
    raw_total_score = float(resting_metrics.get("raw_total_score", resting_metrics.get("total_score", 0.0)))
    adjustment_line = (
        f"Capture: {capture_context} | raw {raw_total_score:.0f} -> adjusted {resting_metrics['total_score']:.0f}"
        if adjustment_active and score_ready
        else f"Capture: {capture_context}"
    )

    if score_ready:
        active_analyzer = analyzer if analyzer is not None else AsymmetryAnalyzer()
        resting_interpretation = active_analyzer.get_clinical_interpretation(resting_metrics["sunnybrook_resting"])
        display_total_score = float(resting_metrics.get("display_total_score", resting_metrics.get("total_score", 0.0)))
        display_resting_score = float(resting_metrics.get("display_resting_score", resting_metrics.get("total_score", 0.0)))
        display_voluntary_score = float(resting_metrics.get("display_voluntary_score", 100.0))
        display_severity = resting_metrics.get("display_severity", resting_interpretation["severity"])
        display_severity_vi = resting_metrics.get("display_severity_vi", resting_interpretation["severity_vi"])
        display_recommendation_vi = resting_metrics.get(
            "display_recommendation_vi",
            resting_interpretation["recommendation_vi"],
        )
        display_color = resting_metrics.get("display_color", resting_interpretation["color"])
        assessment_mode = resting_metrics.get("display_assessment_mode", "resting_only")
        worst_movement = resting_metrics.get("display_worst_movement")
        headline_mode = "Composite Score" if assessment_mode == "resting_plus_voluntary" else "Resting Score"
        if assessment_mode == "awaiting_voluntary_evidence":
            pending_state = resting_metrics.get("display_pending_state", "transition").replace("_", " ")
            score_card_html = (
                "<div style=\"background:#f59e0b;color:white;padding:14px;border-radius:10px;margin-bottom:12px;\">"
                "<div style=\"font-size:13px;opacity:0.9;\">Awaiting Voluntary Evidence</div>"
                "<div style=\"font-size:28px;font-weight:bold;line-height:1.2;margin-top:4px;\">Chua khoa diem tong hop</div>"
                f"<div style=\"font-size:14px;margin-top:8px;\">Dang o phase {pending_state}. Diem se bi phat ngay khi co bat doi xung voluntary duoc xac nhan.</div>"
                f"<div style=\"font-size:12px;margin-top:8px;opacity:0.92;\">Resting baseline {display_resting_score:.0f}/100 da duoc khoa, nhung chua dung lam ket qua cuoi.</div>"
                "</div>"
            )
        else:
            if worst_movement:
                composite_note = f"Worst current movement: {worst_movement.replace('_', ' ')}"
            elif assessment_mode == "resting_plus_voluntary":
                composite_note = "Realtime voluntary asymmetry included in headline score"
            else:
                composite_note = "Neutral resting baseline only"

            score_breakdown = (
                f"Resting {display_resting_score:.0f}/100 | Voluntary {display_voluntary_score:.0f}/100"
                if assessment_mode == "resting_plus_voluntary"
                else f"Resting {display_resting_score:.0f}/100 | Voluntary awaiting evidence"
            )
            score_card_html = (
                f"<div style=\"background:{display_color};color:white;padding:14px;border-radius:10px;margin-bottom:12px;\">"
                f"<div style=\"font-size:13px;opacity:0.9;\">{headline_mode}</div>"
                f"<div style=\"font-size:30px;font-weight:bold;line-height:1;margin-top:4px;\">{display_total_score:.0f}/100</div>"
                f"<div style=\"font-size:18px;margin-top:6px;\">{display_severity} - {display_severity_vi}</div>"
                f"<div style=\"font-size:13px;margin-top:6px;\">{display_recommendation_vi}</div>"
                f"<div style=\"font-size:12px;margin-top:8px;opacity:0.92;\">{composite_note}</div>"
                f"<div style=\"font-size:12px;margin-top:4px;opacity:0.92;\">{score_breakdown}</div>"
                "</div>"
            )
        resting_panel_html = (
            "<div style=\"background:white;padding:14px;border-radius:10px;margin-bottom:12px;\">"
            "<h4 style=\"margin:0 0 10px 0;color:#333;\">Resting Metrics (Neutral Baseline)</h4>"
            "<div style=\"font-size:14px;color:#444;line-height:1.6;\">"
            f"Resting score: {resting_metrics['total_score']:.0f}/100<br>"
            f"Sunnybrook: {resting_metrics['sunnybrook_resting']:.1f}/20 ({resting_interpretation['severity_vi']})<br>"
            f"Eye: {resting_metrics['eye_asymmetry']:.3f} ({resting_metrics.get('eye_score', 0):.1f}/5)<br>"
            f"Mouth: {resting_metrics['mouth_asymmetry']:.3f} ({resting_metrics.get('mouth_score', 0):.1f}/5)<br>"
            f"Brow: {resting_metrics['brow_asymmetry']:.3f} ({resting_metrics.get('brow_score', 0):.1f}/5)<br>"
            f"Quality: {resting_metrics.get('quality', 0):.2f}<br>"
            f"Confidence: overall {confidence_overall:.2f}, critical {confidence_critical:.2f}<br>"
            f"{adjustment_line}<br>"
            f"State: {resting_status}"
            "</div></div>"
        )
    else:
        score_card_html = (
            "<div style=\"background:#f59e0b;color:white;padding:14px;border-radius:10px;margin-bottom:12px;\">"
            "<div style=\"font-size:24px;font-weight:bold;line-height:1.2;\">Calibrating neutral baseline</div>"
            f"<div style=\"font-size:14px;margin-top:8px;\">{resting_status}</div>"
            "</div>"
        )
        resting_panel_html = (
            "<div style=\"background:white;padding:14px;border-radius:10px;margin-bottom:12px;\">"
            "<h4 style=\"margin:0 0 10px 0;color:#333;\">Neutral Capture</h4>"
            "<div style=\"font-size:14px;color:#444;line-height:1.6;\">"
            f"Accepted frames: {resting_metrics.get('resting_samples', 0)} / {resting_metrics.get('resting_required_samples', 4)}<br>"
            f"Quality: {resting_metrics.get('quality', 0):.2f}<br>"
            f"Confidence: overall {confidence_overall:.2f}, critical {confidence_critical:.2f}<br>"
            f"Pose: nose offset {resting_metrics.get('nose_offset', 0):.2f}, eye balance {resting_metrics.get('eye_balance', 0):.2f}<br>"
            f"Frame coverage: area {resting_metrics.get('face_area_ratio', 0):.2f}, height {resting_metrics.get('face_height_ratio', 0):.2f}<br>"
            f"Capture: {capture_context} | context strength {resting_metrics.get('context_adjustment_strength', 0):.2f}<br>"
            f"State: {resting_status}"
            "</div></div>"
        )

    protocol_html = ""
    if protocol_status is not None:
        protocol_html = (
            "<div style='background:#eef6ff;padding:12px;border-radius:8px;margin-bottom:12px;'>"
            f"<strong>Protocol:</strong> {protocol_status['state']}<br>"
            f"<strong>Prompt:</strong> {protocol_status['prompt']}"
            "</div>"
        )

    movement_scores = resting_metrics.get("display_movement_scores", {})
    scored_voluntary_metrics = resting_metrics.get("display_scored_voluntary_metrics", {})
    voluntary_sections = []

    if "smile" in voluntary_metrics:
        smile = voluntary_metrics["smile"]
        smile_scored = scored_voluntary_metrics.get("smile", {})
        smile_effective_ratio = float(smile_scored.get("effective_asymmetry_ratio", smile.get("asymmetry_ratio", 0.0)))
        smile_ratio_label = f"{smile.get('asymmetry_ratio', 0.0):.3f}"
        if abs(smile_effective_ratio - float(smile.get("asymmetry_ratio", 0.0))) >= 0.005:
            smile_ratio_label = f"{smile.get('asymmetry_ratio', 0.0):.3f} -> {smile_effective_ratio:.3f}"
        voluntary_sections.append(
            (
                "<div style='padding:10px;background:#f9f9f9;border-radius:6px;margin-bottom:8px;'>"
                f"<strong>Smile</strong><br>"
                f"Asymmetry: {smile_ratio_label} ({smile_scored.get('severity', smile['severity'])}) | score {movement_scores.get('smile', 100.0):.0f}/100<br>"
                f"Activation - Left: {smile.get('left_activation', smile['left_elevation']):.3f} | Right: {smile.get('right_activation', smile['right_elevation']):.3f}<br>"
                f"Lift - Left: {smile['left_elevation']:.3f} | Right: {smile['right_elevation']:.3f}<br>"
                f"Pull - Left: {smile.get('left_retraction', 0.0):.3f} | Right: {smile.get('right_retraction', 0.0):.3f}<br>"
                f"Affected side: {smile.get('affected_side', 'symmetric')}"
                "</div>"
            )
        )

    if "eye_closure" in voluntary_metrics:
        eye = voluntary_metrics["eye_closure"]
        eye_scored = scored_voluntary_metrics.get("eye_closure", {})
        eye_effective_ratio = float(eye_scored.get("effective_asymmetry_ratio", eye.get("asymmetry_ratio", 0.0)))
        eye_ratio_label = f"{eye.get('asymmetry_ratio', 0.0):.3f}"
        if abs(eye_effective_ratio - float(eye.get("asymmetry_ratio", 0.0))) >= 0.005:
            eye_ratio_label = f"{eye.get('asymmetry_ratio', 0.0):.3f} -> {eye_effective_ratio:.3f}"
        voluntary_sections.append(
            (
                "<div style='padding:10px;background:#f9f9f9;border-radius:6px;margin-bottom:8px;'>"
                f"<strong>Eye Closure</strong><br>"
                f"Asymmetry: {eye_ratio_label} ({eye_scored.get('severity', eye['severity'])}) | score {movement_scores.get('eye_closure', 100.0):.0f}/100<br>"
                f"Left: {eye['left_closure_amount']:.3f} | Right: {eye['right_closure_amount']:.3f}<br>"
                f"Affected side: {eye.get('affected_side', 'symmetric')}"
                "</div>"
            )
        )

    if "frown" in voluntary_metrics:
        frown = voluntary_metrics["frown"]
        frown_scored = scored_voluntary_metrics.get("frown", {})
        frown_effective_ratio = float(frown_scored.get("effective_asymmetry_ratio", frown.get("asymmetry_ratio", 0.0)))
        frown_ratio_label = f"{frown.get('asymmetry_ratio', 0.0):.3f}"
        if abs(frown_effective_ratio - float(frown.get("asymmetry_ratio", 0.0))) >= 0.005:
            frown_ratio_label = f"{frown.get('asymmetry_ratio', 0.0):.3f} -> {frown_effective_ratio:.3f}"
        voluntary_sections.append(
            (
                "<div style='padding:10px;background:#f9f9f9;border-radius:6px;margin-bottom:8px;'>"
                f"<strong>Frown</strong><br>"
                f"Asymmetry: {frown_ratio_label} ({frown_scored.get('severity', frown['severity'])}) | score {movement_scores.get('frown', 100.0):.0f}/100<br>"
                f"Left: {frown['left_depression']:.3f} | Right: {frown['right_depression']:.3f}<br>"
                f"Affected side: {frown.get('affected_side', 'symmetric')}"
                "</div>"
            )
        )

    voluntary_html = "".join(voluntary_sections) or (
        "<p style='margin:0;color:#666;'>Click Start Assessment to begin the guided protocol.</p>"
    )

    return f"""
    <div style="font-family:Arial,sans-serif;padding:18px;background:#f5f5f5;border-radius:12px;">
        {score_card_html}

        {resting_panel_html}

        {protocol_html}

        <div style="background:white;padding:14px;border-radius:10px;margin-bottom:12px;">
            <h4 style="margin:0 0 10px 0;color:#333;">Voluntary Movements</h4>
            {voluntary_html}
        </div>

        <div style="background:#1f2937;color:white;padding:12px;border-radius:10px;font-size:12px;line-height:1.6;">
            Overlay: {smooth_label}<br>
            Headline score: frozen neutral resting score downgraded by realtime voluntary asymmetry after baseline lock<br>
            Phase 05 usage: optional overlay refinement only
        </div>
    </div>
    """


def create_demo():
    """Create the Gradio interface."""

    def start_protocol(request: gr.Request | None = None):
        runtime = _get_runtime(request)
        runtime["protocol_running"] = True
        runtime["voluntary_metrics"] = {}
        runtime["fps_history"] = []
        runtime["protocol_resting_metrics"] = None
        runtime["protocol"].start()
        _reset_temporal_state(runtime, reset_smoother=True, reset_resting=True)
        return "Protocol started. Relax, look straight at the camera, and keep still so neutral resting score can stabilize first."

    def reset_protocol(request: gr.Request | None = None):
        runtime = _get_runtime(request)
        runtime["protocol_running"] = False
        runtime["voluntary_metrics"] = {}
        runtime["fps_history"] = []
        runtime["protocol_resting_metrics"] = None
        runtime["protocol"].reset()
        _reset_temporal_state(runtime, reset_smoother=True, reset_resting=True)
        return "Protocol reset. Click Start Assessment to begin again."

    def cleanup_session_runtime(request: gr.Request | None = None):
        _cleanup_runtime(request)

    with gr.Blocks(title="Facial Asymmetry Detection") as demo:
        gr.Markdown(
            """
            # Facial Asymmetry Detection

            Current runtime contract:
            - Phase 04 FPN winner provides the authoritative raw landmarks.
            - Phase 05 temporal smoothing refines only the displayed overlay.
            - Resting score is stabilized on neutral frames, then frozen during guided movements.
            """
        )

        with gr.Row():
            start_btn = gr.Button("Start Assessment", variant="primary", size="lg")
            reset_btn = gr.Button("Reset", variant="secondary", size="lg")

        status_box = gr.Textbox(
            label="Protocol Status",
            value="Click Start Assessment to begin the guided protocol.",
            interactive=False,
        )

        with gr.Row():
            with gr.Column(scale=1):
                camera_input = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                    label="Camera Input",
                )
            with gr.Column(scale=1):
                analyzed_output = gr.Image(
                    type="numpy",
                    interactive=False,
                    label="Analyzed Output",
                )
            with gr.Column(scale=1):
                metrics_display = gr.HTML(value=DEFAULT_METRICS_HTML, label="Metrics")

        gr.Markdown(
            """
            ---
            Notes:
            - Live webcam mode uses the raw Phase 04 overlay by default so output stays more responsive.
            - Set `ENABLE_PHASE05_OVERLAY=1` only if you explicitly want delayed temporal overlay smoothing.
            - If the temporal checkpoint is missing, the app falls back to raw Phase 04 overlays.
            - The webcam stream drops stale callbacks under load instead of queueing old frames.
            - Keep your face relaxed, frontal, and not too close so the neutral resting score can calibrate.
            - This is a research prototype and is not a medical device.
            """
        )

        start_btn.click(fn=start_protocol, outputs=status_box)
        reset_btn.click(fn=reset_protocol, outputs=status_box)

        camera_input.stream(
            fn=process_frame,
            inputs=[camera_input],
            outputs=[analyzed_output, metrics_display],
            show_progress="hidden",
            queue=False,
            trigger_mode="always_last",
            concurrency_limit=1,
            stream_every=STREAM_EVERY_SEC,
        )
        demo.unload(fn=cleanup_session_runtime)

    return demo


if __name__ == "__main__":
    print("Loading models...")
    print(load_models())
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )
