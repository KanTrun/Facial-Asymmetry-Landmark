"""
Pose-robust voluntary movement asymmetry metrics for stroke/CN VII screening.

The goal here is to score unilateral movement weakness, not punish rigid head
motion. Current landmarks are first aligned into the baseline face frame, then
region-specific movement is measured in that local frame.
"""

from __future__ import annotations

import numpy as np


class VoluntaryMovementAnalyzer:
    """Analyze smile, eye-closure, and frown asymmetry with pose compensation."""

    LEFT_EYE = list(range(36, 42))
    RIGHT_EYE = list(range(42, 48))
    LEFT_BROW = list(range(17, 22))
    RIGHT_BROW = list(range(22, 27))
    ANCHOR_POINTS = [36, 39, 42, 45, 30]

    MOUTH_LEFT_CORNER = 48
    MOUTH_RIGHT_CORNER = 54
    LEFT_EYE_OUTER = 36
    RIGHT_EYE_OUTER = 45

    POSE_CONTEXT_START = 0.05
    POSE_CONTEXT_LIMIT = 0.22

    EYE_NOISE_FLOOR = 0.010
    EYE_POSE_WEIGHT = 0.030
    MOUTH_NOISE_FLOOR = 0.012
    MOUTH_POSE_WEIGHT = 0.040
    BROW_NOISE_FLOOR = 0.006
    BROW_POSE_WEIGHT = 0.015

    AFFECTED_SIDE_TOLERANCE = 0.02

    def classify_severity(self, asymmetry_ratio):
        if asymmetry_ratio < 0.05:
            return "normal"
        if asymmetry_ratio < 0.10:
            return "mild"
        if asymmetry_ratio < 0.20:
            return "moderate"
        return "severe"

    def determine_affected_side(self, left_change, right_change):
        diff = abs(float(left_change) - float(right_change))
        if diff < self.AFFECTED_SIDE_TOLERANCE:
            return "symmetric"
        return "left" if left_change < right_change else "right"

    def compute_smile_asymmetry(self, baseline_landmarks, smile_landmarks):
        measurement = self._measure_smile(baseline_landmarks, smile_landmarks)
        return self._finalize_result(
            measurement,
            left_key="left_activation",
            right_key="right_activation",
        )

    def compute_eye_closure_asymmetry(self, baseline_landmarks, closure_landmarks):
        measurement = self._measure_eye_closure(baseline_landmarks, closure_landmarks)
        return self._finalize_result(
            measurement,
            left_key="left_closure_amount",
            right_key="right_closure_amount",
        )

    def compute_frown_asymmetry(self, baseline_landmarks, frown_landmarks):
        measurement = self._measure_frown(baseline_landmarks, frown_landmarks)
        return self._finalize_result(
            measurement,
            left_key="left_depression",
            right_key="right_depression",
        )

    def _measure_smile(self, baseline_landmarks, current_landmarks):
        baseline, aligned_current, face_horizontal, face_vertical, iod, pose_context = self._prepare_landmarks(
            baseline_landmarks, current_landmarks
        )
        if baseline is None:
            return self._null_measurement("left_activation", "right_activation")

        left_elevation = max(
            0.0,
            float(np.dot(baseline[self.MOUTH_LEFT_CORNER] - aligned_current[self.MOUTH_LEFT_CORNER], face_vertical) / iod),
        )
        right_elevation = max(
            0.0,
            float(
                np.dot(
                    baseline[self.MOUTH_RIGHT_CORNER] - aligned_current[self.MOUTH_RIGHT_CORNER],
                    face_vertical,
                )
                / iod
            ),
        )
        left_retraction = max(
            0.0,
            float(
                np.dot(
                    aligned_current[self.MOUTH_LEFT_CORNER] - baseline[self.MOUTH_LEFT_CORNER],
                    -face_horizontal,
                )
                / iod
            ),
        )
        right_retraction = max(
            0.0,
            float(
                np.dot(
                    aligned_current[self.MOUTH_RIGHT_CORNER] - baseline[self.MOUTH_RIGHT_CORNER],
                    face_horizontal,
                )
                / iod
            ),
        )
        left_activation = max(
            left_elevation,
            0.75 * left_retraction,
            (0.65 * left_elevation) + (0.75 * left_retraction),
        )
        right_activation = max(
            right_elevation,
            0.75 * right_retraction,
            (0.65 * right_elevation) + (0.75 * right_retraction),
        )
        measurement = self._build_measurement(
            left_value=left_activation,
            right_value=right_activation,
            pose_context=pose_context,
            base_noise=self.MOUTH_NOISE_FLOOR,
            pose_weight=self.MOUTH_POSE_WEIGHT,
            left_key="left_activation",
            right_key="right_activation",
        )
        measurement.update(
            {
                "left_elevation": float(left_elevation),
                "right_elevation": float(right_elevation),
                "left_retraction": float(left_retraction),
                "right_retraction": float(right_retraction),
            }
        )
        return measurement

    def _measure_eye_closure(self, baseline_landmarks, current_landmarks):
        baseline, aligned_current, _face_horizontal, _face_vertical, _iod, pose_context = self._prepare_landmarks(
            baseline_landmarks, current_landmarks
        )
        if baseline is None:
            return self._null_measurement("left_closure_amount", "right_closure_amount")

        left_closure = max(0.0, self._eye_opening_ratio(baseline, "left") - self._eye_opening_ratio(aligned_current, "left"))
        right_closure = max(
            0.0,
            self._eye_opening_ratio(baseline, "right") - self._eye_opening_ratio(aligned_current, "right"),
        )
        return self._build_measurement(
            left_value=left_closure,
            right_value=right_closure,
            pose_context=pose_context,
            base_noise=self.EYE_NOISE_FLOOR,
            pose_weight=self.EYE_POSE_WEIGHT,
            left_key="left_closure_amount",
            right_key="right_closure_amount",
        )

    def _measure_frown(self, baseline_landmarks, current_landmarks):
        baseline, aligned_current, _face_horizontal, face_vertical, iod, pose_context = self._prepare_landmarks(
            baseline_landmarks, current_landmarks
        )
        if baseline is None:
            return self._null_measurement("left_depression", "right_depression")

        left_depression = max(
            0.0,
            (self._brow_eye_gap(baseline, "left", face_vertical) - self._brow_eye_gap(aligned_current, "left", face_vertical))
            / iod,
        )
        right_depression = max(
            0.0,
            (
                self._brow_eye_gap(baseline, "right", face_vertical)
                - self._brow_eye_gap(aligned_current, "right", face_vertical)
            )
            / iod,
        )
        return self._build_measurement(
            left_value=float(left_depression),
            right_value=float(right_depression),
            pose_context=pose_context,
            base_noise=self.BROW_NOISE_FLOOR,
            pose_weight=self.BROW_POSE_WEIGHT,
            left_key="left_depression",
            right_key="right_depression",
        )

    def _prepare_landmarks(self, baseline_landmarks, current_landmarks):
        baseline = np.asarray(baseline_landmarks, dtype=np.float32)
        current = np.asarray(current_landmarks, dtype=np.float32)
        if baseline.shape != (68, 2) or current.shape != (68, 2):
            return None, None, None, None, None, None

        left_eye_center = np.mean(baseline[self.LEFT_EYE], axis=0)
        right_eye_center = np.mean(baseline[self.RIGHT_EYE], axis=0)
        eye_vector = right_eye_center - left_eye_center
        iod = float(np.linalg.norm(eye_vector))
        if iod < 1e-6:
            return None, None, None, None, None, None

        face_horizontal = eye_vector / iod
        face_vertical = np.array([-face_horizontal[1], face_horizontal[0]], dtype=np.float32)
        aligned_current = self._align_to_baseline(current, baseline)
        pose_context = max(
            self._pose_context(baseline, iod),
            self._pose_context(aligned_current, iod),
            self._alignment_context(baseline, aligned_current, iod),
        )
        return baseline, aligned_current, face_horizontal, face_vertical, iod, float(pose_context)

    def _build_measurement(
        self,
        left_value,
        right_value,
        pose_context,
        base_noise,
        pose_weight,
        left_key,
        right_key,
    ):
        raw_ratio = abs(float(left_value) - float(right_value))
        noise_floor = float(base_noise + (pose_weight * pose_context))
        asymmetry_ratio = max(0.0, raw_ratio - noise_floor)
        return {
            left_key: float(left_value),
            right_key: float(right_value),
            "raw_asymmetry_ratio": float(raw_ratio),
            "noise_floor": noise_floor,
            "pose_context": float(pose_context),
            "pose_stability": float(max(0.0, 1.0 - (0.55 * pose_context))),
            "asymmetry_ratio": float(asymmetry_ratio),
        }

    def _finalize_result(self, measurement, left_key, right_key):
        result = dict(measurement)
        left_value = float(result.get(left_key, 0.0))
        right_value = float(result.get(right_key, 0.0))
        result["severity"] = self.classify_severity(result.get("asymmetry_ratio", 0.0))
        if result.get("asymmetry_ratio", 0.0) <= 1e-6:
            result["affected_side"] = "symmetric"
        else:
            result["affected_side"] = self.determine_affected_side(left_value, right_value)
        return result

    def _eye_opening_ratio(self, landmarks, eye):
        if eye == "left":
            upper = np.mean(landmarks[[37, 38]], axis=0)
            lower = np.mean(landmarks[[41, 40]], axis=0)
            outer = landmarks[36]
            inner = landmarks[39]
        else:
            upper = np.mean(landmarks[[43, 44]], axis=0)
            lower = np.mean(landmarks[[47, 46]], axis=0)
            outer = landmarks[45]
            inner = landmarks[42]

        opening = float(np.linalg.norm(upper - lower))
        width = float(np.linalg.norm(outer - inner))
        return opening / max(width, 1e-6)

    def _brow_eye_gap(self, landmarks, side, face_vertical):
        if side == "left":
            brow_center = np.mean(landmarks[self.LEFT_BROW], axis=0)
            eye_center = np.mean(landmarks[self.LEFT_EYE], axis=0)
        else:
            brow_center = np.mean(landmarks[self.RIGHT_BROW], axis=0)
            eye_center = np.mean(landmarks[self.RIGHT_EYE], axis=0)
        return abs(float(np.dot(brow_center - eye_center, face_vertical)))

    def _align_to_baseline(self, current, baseline):
        source = current[self.ANCHOR_POINTS]
        target = baseline[self.ANCHOR_POINTS]
        scale, rotation, translation = self._similarity_transform(source, target)
        return (scale * (rotation @ current.T)).T + translation

    def _similarity_transform(self, source, target):
        source = np.asarray(source, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        source_mean = np.mean(source, axis=0)
        target_mean = np.mean(target, axis=0)
        source_centered = source - source_mean
        target_centered = target - target_mean
        source_variance = max(float(np.mean(np.sum(source_centered**2, axis=1))), 1e-8)
        covariance = (target_centered.T @ source_centered) / float(source.shape[0])

        u_matrix, singular_values, v_transpose = np.linalg.svd(covariance)
        correction = np.eye(2, dtype=np.float64)
        if np.linalg.det(u_matrix) * np.linalg.det(v_transpose) < 0.0:
            correction[-1, -1] = -1.0

        rotation = u_matrix @ correction @ v_transpose
        scale = float(np.trace(np.diag(singular_values) @ correction) / source_variance)
        translation = target_mean - (scale * (rotation @ source_mean))
        return scale, rotation.astype(np.float32), translation.astype(np.float32)

    def _pose_context(self, landmarks, iod):
        left_eye_center = np.mean(landmarks[self.LEFT_EYE], axis=0)
        right_eye_center = np.mean(landmarks[self.RIGHT_EYE], axis=0)
        face_center = (left_eye_center + right_eye_center) / 2.0
        face_horizontal = (right_eye_center - left_eye_center) / max(iod, 1e-6)
        nose_tip = landmarks[30]
        nose_offset = abs(float(np.dot(nose_tip - face_center, face_horizontal))) / max(iod, 1e-6)
        left_nose_distance = float(np.linalg.norm(landmarks[30] - left_eye_center))
        right_nose_distance = float(np.linalg.norm(landmarks[30] - right_eye_center))
        eye_balance = abs(left_nose_distance - right_nose_distance) / max(iod, 1e-6)
        pose_signal = max(nose_offset, eye_balance)
        return self._clamp_unit(
            (pose_signal - self.POSE_CONTEXT_START)
            / max(self.POSE_CONTEXT_LIMIT - self.POSE_CONTEXT_START, 1e-6)
        )

    def _alignment_context(self, baseline, aligned_current, iod):
        anchor_error = np.linalg.norm(
            aligned_current[self.ANCHOR_POINTS] - baseline[self.ANCHOR_POINTS],
            axis=1,
        )
        mean_anchor_error = float(np.mean(anchor_error)) / max(iod, 1e-6)
        return self._clamp_unit((mean_anchor_error - 0.01) / 0.08)

    def _null_measurement(self, left_key, right_key):
        return {
            "asymmetry_ratio": 0.0,
            "raw_asymmetry_ratio": 0.0,
            "noise_floor": 0.0,
            "pose_context": 0.0,
            "pose_stability": 1.0,
            left_key: 0.0,
            right_key: 0.0,
        }

    @staticmethod
    def _clamp_unit(value):
        return float(min(1.0, max(0.0, value)))
