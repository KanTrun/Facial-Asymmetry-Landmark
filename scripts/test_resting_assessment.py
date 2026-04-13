"""Focused regression checks for resting-score stability."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from clinical.asymmetry_metrics import AsymmetryAnalyzer
from clinical.resting_assessment import RestingAssessmentTracker


def make_symmetric_landmarks():
    landmarks = np.zeros((68, 2), dtype=np.float32)

    jaw = np.array(
        [
            [40, 120], [45, 130], [50, 140], [56, 150], [64, 158], [72, 164], [82, 168], [91, 170],
            [100, 171], [109, 170], [118, 168], [128, 164], [136, 158], [144, 150], [150, 140], [155, 130], [160, 120],
        ],
        dtype=np.float32,
    )
    left_brow = np.array(
        [[58, 70], [64, 68], [70, 67], [76, 68], [82, 70]],
        dtype=np.float32,
    )
    right_brow = np.array(
        [[118, 70], [124, 68], [130, 67], [136, 68], [142, 70]],
        dtype=np.float32,
    )
    left_eye = np.array(
        [[60, 90], [66, 86], [74, 86], [80, 90], [74, 94], [66, 94]],
        dtype=np.float32,
    )
    right_eye = np.array(
        [[120, 90], [126, 86], [134, 86], [140, 90], [134, 94], [126, 94]],
        dtype=np.float32,
    )
    nose_bridge = np.array(
        [[100, 92], [100, 100], [100, 106], [100, 112]],
        dtype=np.float32,
    )
    nose_lower = np.array(
        [[88, 118], [94, 123], [100, 126], [106, 123], [112, 118]],
        dtype=np.float32,
    )
    mouth_outer = np.array(
        [
            [78, 140], [84, 136], [92, 134], [100, 134], [108, 134], [116, 136],
            [122, 140], [116, 145], [108, 148], [100, 149], [92, 148], [84, 145],
        ],
        dtype=np.float32,
    )
    mouth_inner = np.array(
        [[86, 140], [92, 138], [100, 138], [108, 138], [114, 140], [108, 143], [100, 144], [92, 143]],
        dtype=np.float32,
    )

    landmarks[0:17] = jaw
    landmarks[17:22] = left_brow
    landmarks[22:27] = right_brow
    landmarks[27:31] = nose_bridge
    landmarks[31:36] = nose_lower
    landmarks[36:42] = left_eye
    landmarks[42:48] = right_eye
    landmarks[48:60] = mouth_outer
    landmarks[60:68] = mouth_inner
    return landmarks


def test_resting_assessment_regressions():
    analyzer = AsymmetryAnalyzer()
    symmetric = make_symmetric_landmarks()
    metrics = analyzer.compute_all_metrics(symmetric, confidences=np.ones(68, dtype=np.float32))
    assert metrics["total_score"] >= 99.0, f"Expected near-perfect neutral score, got {metrics['total_score']}"

    mild_eye = symmetric.copy()
    mild_eye[43:45, 1] += 1.0
    mild_eye[46:48, 1] -= 1.0
    mild_eye_metrics = analyzer.compute_all_metrics(mild_eye, confidences=np.ones(68, dtype=np.float32))
    assert mild_eye_metrics["eye_score"] >= 4.0, f"Mild neutral eye asymmetry was over-penalized: {mild_eye_metrics}"
    assert mild_eye_metrics["total_score"] >= 95.0, f"Relaxed face should stay high-scoring: {mild_eye_metrics}"

    eyebrow_shape = symmetric.copy()
    eyebrow_shape[22:27, 0] += 6.0
    eyebrow_shape_metrics = analyzer.compute_all_metrics(
        eyebrow_shape, confidences=np.ones(68, dtype=np.float32)
    )
    assert eyebrow_shape_metrics["brow_score"] >= 4.5, (
        f"Horizontal brow shape drift should not look like severe brow palsy: {eyebrow_shape_metrics}"
    )

    mouth_width = symmetric.copy()
    mouth_width[54, 0] -= 8.0
    mouth_width_metrics = analyzer.compute_all_metrics(
        mouth_width, confidences=np.ones(68, dtype=np.float32)
    )
    assert mouth_width_metrics["mouth_score"] >= 4.5, (
        f"Horizontal mouth-width drift should not look like mouth-corner droop: {mouth_width_metrics}"
    )

    frame_shape = (240, 200)

    close_tracker = RestingAssessmentTracker(analyzer)
    close_center = np.mean(symmetric, axis=0)
    close_case = (symmetric - close_center) * 1.20 + close_center
    close_metrics = None
    for _ in range(4):
        close_metrics = close_tracker.update(
            close_case,
            confidences=np.ones(68, dtype=np.float32),
            allow_update=True,
            frame_shape=(260, 220),
        )
    assert close_metrics is not None
    assert close_metrics["resting_ready"], "Moderately close neutral face should still stabilize"
    assert close_metrics["resting_frame_accepted"], "Moderately close neutral frame should be accepted"
    assert close_metrics["capture_context"] == "close-face", close_metrics["capture_context"]
    assert close_metrics["total_score"] >= 95.0, close_metrics

    far_tracker = RestingAssessmentTracker(analyzer)
    far_center = np.mean(symmetric, axis=0)
    far_case = (symmetric - far_center) * 0.72 + far_center
    far_metrics = None
    for _ in range(4):
        far_metrics = far_tracker.update(
            far_case,
            confidences=np.ones(68, dtype=np.float32),
            allow_update=True,
            frame_shape=(360, 320),
        )
    assert far_metrics is not None
    assert far_metrics["resting_ready"], "Far neutral face should still stabilize"
    assert far_metrics["resting_frame_accepted"], "Far neutral frame should be accepted"
    assert far_metrics["capture_context"] == "far-face", far_metrics["capture_context"]
    assert far_metrics["total_score"] >= 95.0, far_metrics

    pose_tracker = RestingAssessmentTracker(analyzer)
    turned = symmetric.copy()
    turned[30, 0] += 12.0
    pose_metrics = pose_tracker.update(
        turned,
        confidences=np.ones(68, dtype=np.float32),
        allow_update=True,
        frame_shape=(320, 280),
    )
    assert not pose_metrics["resting_frame_accepted"], "Non-frontal face should not be accepted as neutral baseline"
    assert "frontal" in pose_metrics["resting_message"], pose_metrics["resting_message"]

    tracker = RestingAssessmentTracker(analyzer)

    rng = np.random.default_rng(7)
    stable_metrics = None
    for _ in range(6):
        jitter = rng.normal(0.0, 0.35, size=(68, 2)).astype(np.float32)
        stable_metrics = tracker.update(
            symmetric + jitter,
            confidences=np.ones(68, dtype=np.float32),
            allow_update=True,
            frame_shape=frame_shape,
        )

    assert stable_metrics is not None
    assert stable_metrics["resting_ready"], "Tracker should become ready after stable neutral frames"
    assert stable_metrics["display_score_ready"], "Ready neutral score should be displayable"
    assert stable_metrics["total_score"] >= 95.0, f"Stable neutral score drifted too low: {stable_metrics['total_score']}"

    last_total = stable_metrics["total_score"]
    low_conf = np.ones(68, dtype=np.float32)
    low_conf[[48, 51, 54, 57]] = 0.1

    distorted = symmetric.copy()
    distorted[54, 1] += 18.0
    hold_metrics = tracker.update(
        distorted,
        confidences=low_conf,
        allow_update=True,
        frame_shape=frame_shape,
    )
    assert hold_metrics["resting_state"] == "holding", f"Expected hold state, got {hold_metrics['resting_state']}"
    assert abs(hold_metrics["total_score"] - last_total) < 1e-5, "Low-confidence outlier should not change resting score"

    context_tracker = RestingAssessmentTracker(analyzer)
    context_case = symmetric.copy()
    context_center = np.mean(context_case, axis=0)
    context_case = (context_case - context_center) * 1.12 + context_center
    context_case[30, 0] += 4.0
    context_case[54, 1] += 10.0
    context_case[48, 1] -= 2.0
    context_case[22:27, 1] += 4.0

    context_metrics = None
    for _ in range(4):
        context_metrics = context_tracker.update(
            context_case,
            confidences=np.ones(68, dtype=np.float32),
            allow_update=True,
            frame_shape=(250, 220),
        )

    assert context_metrics is not None
    assert context_metrics["resting_ready"], "Borderline context frame should still stabilize after repeated valid samples"
    assert context_metrics["score_adjustment_active"], "Borderline close/pose case should activate context-aware score damping"
    assert context_metrics["capture_context"] in {"close-face", "mild-pose"}, context_metrics["capture_context"]
    assert context_metrics["total_score"] > context_metrics["raw_total_score"] + 1.0, (
        f"Context-aware scoring should soften borderline false-low frames: {context_metrics}"
    )
    assert context_metrics["total_score"] >= 68.0, (
        f"Borderline context should not collapse to a severe-looking neutral score: {context_metrics}"
    )

    smile = symmetric.copy()
    smile[48, 1] -= 14.0
    smile[54, 1] -= 14.0
    frozen_metrics = tracker.update(
        smile,
        confidences=np.ones(68, dtype=np.float32),
        allow_update=False,
        frame_shape=frame_shape,
    )
    assert frozen_metrics["resting_state"] == "frozen", f"Expected frozen state, got {frozen_metrics['resting_state']}"
    assert abs(frozen_metrics["total_score"] - last_total) < 1e-5, "Protocol frames must keep the neutral resting score frozen"

    print("Resting assessment regression checks PASSED")


def main():
    test_resting_assessment_regressions()


if __name__ == "__main__":
    main()
