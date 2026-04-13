"""Synthetic regressions for pose-robust voluntary movement scoring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from clinical.asymmetry_metrics import AsymmetryAnalyzer
from clinical.clinical_interpreter import ClinicalInterpreter
from clinical.movement_protocol import MovementProtocol, State
from clinical.voluntary_movement_metrics import VoluntaryMovementAnalyzer
from scripts.test_resting_assessment import make_symmetric_landmarks


def rotate(points, degrees):
    radians = np.deg2rad(degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    center = np.mean(points, axis=0)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    return (points - center) @ rotation.T + center


def fake_yaw(points, amount=0.2):
    warped = points.copy()
    center = np.mean(warped, axis=0)
    offset_x = warped[:, 0] - center[0]
    scale = np.where(offset_x > 0.0, 1.0 - amount, 1.0 + (amount * 0.25))
    warped[:, 0] = center[0] + (offset_x * scale)
    warped[30, 0] += 40.0 * amount
    return warped


def scale_about_center(points, factor):
    center = np.mean(points, axis=0)
    return (points - center) * factor + center


def test_voluntary_movement_metrics():
    analyzer = VoluntaryMovementAnalyzer()
    resting_analyzer = AsymmetryAnalyzer()
    clinical_interpreter = ClinicalInterpreter()
    protocol = MovementProtocol()
    baseline = make_symmetric_landmarks().astype(np.float32)
    resting_metrics = resting_analyzer.compute_all_metrics(
        baseline,
        confidences=np.ones(68, dtype=np.float32),
    )

    pose_only_cases = {
        "roll": rotate(baseline, 15.0),
        "yaw": fake_yaw(baseline, 0.25),
        "far": scale_about_center(baseline, 0.82),
        "close": scale_about_center(baseline, 1.20),
    }

    for label, landmarks in pose_only_cases.items():
        smile = analyzer.compute_smile_asymmetry(baseline, landmarks)
        eye = analyzer.compute_eye_closure_asymmetry(baseline, landmarks)
        frown = analyzer.compute_frown_asymmetry(baseline, landmarks)
        composite = clinical_interpreter.interpret_assessment(
            resting_metrics,
            {
                "smile": smile,
                "eye_closure": eye,
                "frown": frown,
            },
        )

        assert smile["severity"] == "normal", f"{label} pose leaked into smile asymmetry: {smile}"
        assert eye["severity"] == "normal", f"{label} pose leaked into eye asymmetry: {eye}"
        assert frown["severity"] == "normal", f"{label} pose leaked into frown asymmetry: {frown}"
        assert composite["overall_score_100"] >= 95.0, (
            f"{label} pose drift should keep composite score high: {composite}"
        )
        assert protocol.validate_movement(State.SMILE, landmarks, baseline) is False, (
            f"{label} pose drift should not fake a smile"
        )
        assert protocol.validate_movement(State.EYE_CLOSURE, landmarks, baseline) is False, (
            f"{label} pose drift should not fake an eye closure"
        )
        assert protocol.validate_movement(State.FROWN, landmarks, baseline) is False, (
            f"{label} pose drift should not fake a frown"
        )

    symmetric_smile = baseline.copy()
    symmetric_smile[48, 1] -= 8.0
    symmetric_smile[54, 1] -= 8.0
    symmetric_smile_roll = rotate(symmetric_smile, 12.0)
    symmetric_smile_metrics = analyzer.compute_smile_asymmetry(baseline, symmetric_smile_roll)
    symmetric_smile_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"smile": symmetric_smile_metrics},
    )
    assert symmetric_smile_metrics["severity"] == "normal", symmetric_smile_metrics
    assert symmetric_smile_assessment["overall_score_100"] >= 95.0, symmetric_smile_assessment
    assert protocol.validate_movement(State.SMILE, symmetric_smile_roll, baseline) is True

    wink = baseline.copy()
    wink[[37, 38], 1] += 3.0
    wink[[40, 41], 1] -= 3.0
    wink_metrics = analyzer.compute_eye_closure_asymmetry(baseline, wink)
    wink_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"eye_closure": wink_metrics},
    )
    assert wink_metrics["severity"] in {"moderate", "severe"}, wink_metrics
    assert wink_metrics["affected_side"] == "right", wink_metrics
    assert wink_assessment["overall_severity"] == "severe", wink_assessment
    assert wink_assessment["overall_score_100"] <= 25.0, wink_assessment
    assert protocol.validate_movement(State.EYE_CLOSURE, wink, baseline) is True

    wink_yaw_metrics = analyzer.compute_eye_closure_asymmetry(baseline, fake_yaw(wink, 0.20))
    wink_yaw_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"eye_closure": wink_yaw_metrics},
    )
    assert wink_yaw_metrics["asymmetry_ratio"] >= 0.20, wink_yaw_metrics
    assert wink_yaw_metrics["affected_side"] == "right", wink_yaw_metrics
    assert wink_yaw_assessment["overall_score_100"] <= 25.0, wink_yaw_assessment

    smile = baseline.copy()
    smile[48, 1] -= 10.0
    smile[54, 1] -= 2.0
    smile_metrics = analyzer.compute_smile_asymmetry(baseline, smile)
    smile_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"smile": smile_metrics},
    )
    assert smile_metrics["severity"] in {"mild", "moderate", "severe"}, smile_metrics
    assert smile_metrics["affected_side"] == "right", smile_metrics
    assert smile_assessment["overall_severity"] in {"moderate", "severe"}, smile_assessment
    assert smile_assessment["overall_score_100"] <= 40.0, smile_assessment
    assert (
        smile_assessment["scored_voluntary_metrics"]["smile"]["effective_asymmetry_ratio"]
        > smile_metrics["asymmetry_ratio"]
    ), smile_assessment
    assert protocol.validate_movement(State.SMILE, smile, baseline) is True

    smile_yaw_metrics = analyzer.compute_smile_asymmetry(baseline, fake_yaw(smile, 0.20))
    smile_yaw_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"smile": smile_yaw_metrics},
    )
    assert smile_yaw_metrics["asymmetry_ratio"] >= 0.09, smile_yaw_metrics
    assert smile_yaw_metrics["affected_side"] == "right", smile_yaw_metrics
    assert smile_yaw_assessment["overall_score_100"] <= 40.0, smile_yaw_assessment

    mouth_pull = baseline.copy()
    mouth_pull[48, 0] -= 10.0
    mouth_pull[49, 0] -= 6.0
    mouth_pull[59, 0] -= 4.0
    mouth_pull_metrics = analyzer.compute_smile_asymmetry(baseline, mouth_pull)
    mouth_pull_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"smile": mouth_pull_metrics},
    )
    assert mouth_pull_metrics["severity"] in {"mild", "moderate", "severe"}, mouth_pull_metrics
    assert mouth_pull_metrics["left_retraction"] > 0.10, mouth_pull_metrics
    assert mouth_pull_metrics["affected_side"] == "right", mouth_pull_metrics
    assert mouth_pull_assessment["overall_score_100"] <= 35.0, mouth_pull_assessment
    assert protocol.validate_movement(State.SMILE, mouth_pull, baseline) is True

    frown = baseline.copy()
    frown[17:22, 1] += 5.0
    frown_metrics = analyzer.compute_frown_asymmetry(baseline, frown)
    frown_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"frown": frown_metrics},
    )
    assert frown_metrics["severity"] in {"mild", "moderate", "severe"}, frown_metrics
    assert frown_metrics["affected_side"] == "right", frown_metrics
    assert frown_assessment["overall_severity"] in {"moderate", "severe"}, frown_assessment
    assert frown_assessment["overall_score_100"] <= 60.0, frown_assessment
    assert protocol.validate_movement(State.FROWN, frown, baseline) is True

    frown_yaw_metrics = analyzer.compute_frown_asymmetry(baseline, fake_yaw(frown, 0.20))
    frown_yaw_assessment = clinical_interpreter.interpret_assessment(
        resting_metrics,
        {"frown": frown_yaw_metrics},
    )
    assert frown_yaw_metrics["asymmetry_ratio"] >= 0.05, frown_yaw_metrics
    assert frown_yaw_metrics["affected_side"] == "right", frown_yaw_metrics
    assert frown_yaw_assessment["overall_score_100"] <= 85.0, frown_yaw_assessment
    assert frown_yaw_assessment["overall_score_100"] > frown_assessment["overall_score_100"], (
        frown_yaw_assessment,
        frown_assessment,
    )

    print("Voluntary movement pose-robustness checks PASSED")


def main():
    test_voluntary_movement_metrics()


if __name__ == "__main__":
    main()
