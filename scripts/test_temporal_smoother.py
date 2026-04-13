"""Test TemporalSmoother integration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from clinical.asymmetry_metrics import AsymmetryAnalyzer
from clinical.asymmetry_visualizer import AsymmetryVisualizer
from clinical.clinical_interpreter import ClinicalInterpreter
from clinical.temporal_fusion import TemporalSmoother
from demo.gradio_app import (
    _apply_protocol_display_state,
    _build_metrics_signature,
    _capture_validated_snapshot,
    create_demo,
    generate_metrics_html,
)


def test_temporal_smoother_integration():
    print("Testing TemporalSmoother...")

    project_root = Path(__file__).parent.parent
    smoother = TemporalSmoother(
        str(project_root / "assets/models/temporal_fusion_lstm_best.pt"),
        device="cpu",
    )
    print("Smoother initialized")
    print(f"  output_delay_frames={smoother.output_delay_frames}")

    landmarks = np.random.rand(68, 2).astype(np.float32)

    for i in range(12):
        out = smoother.smooth(landmarks)
        status = "LSTM active" if smoother.is_warmed_up else "warmup"
        print(f"  Frame {i + 1:2d}: {status:12s} | output range: [{out.min():.3f}, {out.max():.3f}]")

    print("\nTemporalSmoother integration test PASSED!")

    smoother.reset()
    print("Reset works")

    out = smoother.smooth(landmarks)
    assert out.min() >= 0.0 and out.max() <= 1.0, "Output out of range!"
    print("Output range correct [0, 1]")

    print("\nTesting Gradio runtime contract...")
    analyzer = AsymmetryAnalyzer()
    clinical_interpreter = ClinicalInterpreter()
    visualizer = AsymmetryVisualizer(analyzer)
    dummy_image = np.zeros((360, 480, 3), dtype=np.uint8)
    dummy_landmarks = np.random.rand(68, 2).astype(np.float32)
    dummy_landmarks[:, 0] *= 480
    dummy_landmarks[:, 1] *= 360
    dummy_confidences = np.ones(68, dtype=np.float32)
    dummy_metrics = analyzer.compute_all_metrics(dummy_landmarks)

    rendered = visualizer.create_full_visualization(
        dummy_image,
        dummy_landmarks,
        dummy_metrics,
        confidences=dummy_confidences,
        smooth_label="Phase 05 overlay",
        debug_text=analyzer.get_debug_string(),
        compact_mode=True,
        show_heatmap=False,
        show_report=False,
    )
    assert rendered.shape == dummy_image.shape, "Visualizer output shape mismatch!"
    print("Visualizer runtime signature PASSED")

    html = generate_metrics_html(dummy_metrics, {}, None, 12.5, "Raw Phase 04 overlay")
    assert "headline score" in html.lower(), "Metrics HTML lost composite scoring contract!"
    assert "voluntary 100/100" not in html.lower(), "Unassessed voluntary score should not render as perfect!"
    print("Metrics HTML contract PASSED")

    stable_signature = _build_metrics_signature(
        {"state": "smile", "prompt": "Please smile!", "progress": 0.10, "movement_detected": False},
        dummy_metrics,
        {},
    )
    progress_only_signature = _build_metrics_signature(
        {"state": "smile", "prompt": "Please smile!", "progress": 0.85, "movement_detected": True},
        dummy_metrics,
        {},
    )
    assert stable_signature == progress_only_signature, "Progress-only changes should not rerender metrics HTML!"
    print("Semantic HTML signature PASSED")

    accepted_snapshots = {}
    _capture_validated_snapshot(
        accepted_snapshots,
        "smile",
        {
            "severity": "mild",
            "asymmetry_ratio": 0.08,
            "pose_stability": 0.60,
            "left_elevation": 0.10,
            "right_elevation": 0.20,
        },
        movement_detected=True,
        clinical_interpreter=clinical_interpreter,
    )
    _capture_validated_snapshot(
        accepted_snapshots,
        "smile",
        {
            "severity": "normal",
            "asymmetry_ratio": 0.01,
            "pose_stability": 1.00,
            "left_elevation": 0.14,
            "right_elevation": 0.15,
        },
        movement_detected=True,
        clinical_interpreter=clinical_interpreter,
    )
    assert accepted_snapshots["smile"]["severity"] == "mild", accepted_snapshots

    _capture_validated_snapshot(
        accepted_snapshots,
        "smile",
        {
            "severity": "moderate",
            "asymmetry_ratio": 0.12,
            "pose_stability": 0.55,
            "left_elevation": 0.08,
            "right_elevation": 0.20,
        },
        movement_detected=True,
        clinical_interpreter=clinical_interpreter,
    )
    assert accepted_snapshots["smile"]["severity"] == "moderate", accepted_snapshots

    calibrated_snapshots = {}
    _capture_validated_snapshot(
        calibrated_snapshots,
        "smile",
        {
            "severity": "moderate",
            "asymmetry_ratio": 0.120,
            "pose_stability": 0.80,
            "left_activation": 0.120,
            "right_activation": 0.000,
        },
        movement_detected=True,
        clinical_interpreter=clinical_interpreter,
    )
    _capture_validated_snapshot(
        calibrated_snapshots,
        "smile",
        {
            "severity": "moderate",
            "asymmetry_ratio": 0.118,
            "pose_stability": 0.75,
            "left_activation": 0.180,
            "right_activation": 0.062,
        },
        movement_detected=True,
        clinical_interpreter=clinical_interpreter,
    )
    assert calibrated_snapshots["smile"]["left_activation"] == 0.180, calibrated_snapshots
    print("Validated snapshot retention PASSED")

    pending_metrics = dict(dummy_metrics)
    pending_metrics.update(
        {
            "display_score_ready": False,
            "resting_ready": False,
            "resting_samples": 1,
            "resting_required_samples": 4,
            "resting_message": "Calibrating neutral baseline: move slightly farther from camera",
            "quality": 0.95,
            "confidence_overall": 0.97,
            "confidence_critical": 0.97,
            "nose_offset": 0.05,
            "eye_balance": 0.04,
            "capture_context": "close-face",
            "context_adjustment_strength": 0.62,
            "face_area_ratio": 0.41,
            "face_height_ratio": 0.81,
        }
    )
    pending_html = generate_metrics_html(pending_metrics, {}, None, 12.5, "Raw Phase 04 overlay")
    assert "calibrating neutral baseline" in pending_html.lower(), "Pending neutral capture card missing!"
    assert "capture:" in pending_html.lower(), "Context line missing from pending neutral capture HTML!"
    print("Pending neutral capture HTML PASSED")

    composite_metrics = dict(dummy_metrics)
    composite_metrics.update(
        {
            "display_total_score": 18.0,
            "display_resting_score": 99.0,
            "display_voluntary_score": 18.0,
            "display_overall_severity": "severe",
            "display_severity": "Severe",
            "display_severity_vi": "Nghiem trong",
            "display_recommendation_vi": "Can chu y khan cap",
            "display_color": "#F44336",
            "display_worst_movement": "eye_closure",
            "display_assessment_mode": "resting_plus_voluntary",
            "display_movement_scores": {"eye_closure": 18.0},
        }
    )
    awaiting_metrics = _apply_protocol_display_state(
        dict(composite_metrics),
        {"state": "transition", "prompt": "Get ready: Please smile!", "progress": 0.15, "movement_detected": False},
        {},
    )
    awaiting_html = generate_metrics_html(
        awaiting_metrics,
        {},
        {"state": "transition", "prompt": "Get ready: Please smile!", "progress": 0.15, "movement_detected": False},
        12.5,
        "Raw Phase 04 overlay",
    )
    assert "awaiting voluntary evidence" in awaiting_html.lower(), awaiting_html
    assert "chua khoa diem tong hop" in awaiting_html.lower(), awaiting_html
    print("Awaiting voluntary evidence HTML PASSED")

    live_transition_metrics = _apply_protocol_display_state(
        dict(composite_metrics),
        {"state": "transition", "prompt": "Get ready: Please smile!", "progress": 0.15, "movement_detected": False},
        {
            "smile": {
                "severity": "moderate",
                "asymmetry_ratio": 0.12,
                "left_activation": 0.18,
                "right_activation": 0.03,
                "left_elevation": 0.12,
                "right_elevation": 0.01,
                "left_retraction": 0.07,
                "right_retraction": 0.00,
                "affected_side": "right",
            }
        },
    )
    live_transition_html = generate_metrics_html(
        live_transition_metrics,
        {
            "smile": {
                "severity": "moderate",
                "asymmetry_ratio": 0.12,
                "left_activation": 0.18,
                "right_activation": 0.03,
                "left_elevation": 0.12,
                "right_elevation": 0.01,
                "left_retraction": 0.07,
                "right_retraction": 0.00,
                "affected_side": "right",
            }
        },
        {"state": "transition", "prompt": "Get ready: Please smile!", "progress": 0.15, "movement_detected": False},
        12.5,
        "Raw Phase 04 overlay",
    )
    assert "awaiting voluntary evidence" not in live_transition_html.lower(), live_transition_html
    assert "activation - left" in live_transition_html.lower(), live_transition_html
    print("Transition live-asymmetry HTML PASSED")

    composite_html = generate_metrics_html(
        composite_metrics,
        {
            "eye_closure": {
                "severity": "severe",
                "asymmetry_ratio": 0.24,
                "left_closure_amount": 0.05,
                "right_closure_amount": 0.29,
                "affected_side": "right",
            }
        },
        None,
        12.5,
        "Raw Phase 04 overlay",
    )
    assert "18/100" in composite_html, "Composite headline score did not override resting score!"
    assert "worst current movement: eye closure" in composite_html.lower(), composite_html
    assert "resting 99/100 | voluntary 18/100" in composite_html.lower(), composite_html
    print("Composite headline HTML PASSED")

    demo = create_demo()
    assert demo is not None, "Gradio demo creation failed!"
    print("Gradio demo creation PASSED")

    print("\nALL INTEGRATION TESTS PASSED!")


def main():
    test_temporal_smoother_integration()


if __name__ == "__main__":
    main()
