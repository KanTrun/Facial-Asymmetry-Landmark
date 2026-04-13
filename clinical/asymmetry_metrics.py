"""
Tilt-robust resting asymmetry metrics for facial palsy screening.

The runtime uses these metrics as a Sunnybrook-inspired resting symmetry signal.
They are intended for neutral-face assessment only and should not be recomputed
on smile / eye-closure / frown frames.
"""

from __future__ import annotations

import numpy as np


class AsymmetryAnalyzer:
    """
    Tilt-robust resting asymmetry analysis for 68-point iBUG landmarks.

    Landmark groups:
    - Left brow: 17-21
    - Right brow: 22-26
    - Left eye: 36-41
    - Right eye: 42-47
    - Mouth corners: 48 and 54
    """

    EYE_NOISE_FLOOR = 0.01
    MOUTH_NOISE_FLOOR = 0.015
    BROW_NOISE_FLOOR = 0.01

    EYE_THRESHOLD = 0.015
    MOUTH_THRESHOLD = 0.03
    BROW_THRESHOLD = 0.025

    EYE_MULTIPLIER = 90
    MOUTH_MULTIPLIER = 60
    BROW_MULTIPLIER = 70

    MIN_IOD_PIXELS = 40.0
    SOFT_POSE_CONTEXT_START = 0.04
    SOFT_POSE_CONTEXT_LIMIT = 0.16

    def __init__(self) -> None:
        self.LEFT_EYE = list(range(36, 42))
        self.RIGHT_EYE = list(range(42, 48))
        self.LEFT_BROW = list(range(17, 22))
        self.RIGHT_BROW = list(range(22, 27))
        self.MOUTH_LEFT = 48
        self.MOUTH_RIGHT = 54
        self.NOSE_TIP = 30
        self.debug = True
        self.last_debug: dict[str, float] = {}

    def get_eye_centroids(self, landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        left_center = np.mean(landmarks[self.LEFT_EYE], axis=0)
        right_center = np.mean(landmarks[self.RIGHT_EYE], axis=0)
        return left_center, right_center

    def calculate_iod(self, landmarks: np.ndarray) -> float:
        left_eye_center, right_eye_center = self.get_eye_centroids(landmarks)
        return float(np.linalg.norm(right_eye_center - left_eye_center))

    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        landmarks = np.asarray(landmarks, dtype=np.float32)
        iod = self.calculate_iod(landmarks)
        if iod < 1e-6:
            return landmarks
        return landmarks / iod

    def summarize_confidences(self, confidences) -> dict[str, float]:
        if confidences is None:
            return {
                "overall": 1.0,
                "critical": 1.0,
                "eye": 1.0,
                "mouth": 1.0,
                "brow": 1.0,
            }

        conf = np.asarray(confidences, dtype=np.float32).reshape(-1)
        if conf.size == 0:
            return {
                "overall": 0.0,
                "critical": 0.0,
                "eye": 0.0,
                "mouth": 0.0,
                "brow": 0.0,
            }

        usable = conf[:68] if conf.size >= 68 else np.pad(conf, (0, 68 - conf.size))
        eye_conf = float(np.mean(usable[self.LEFT_EYE + self.RIGHT_EYE]))
        mouth_conf = float(np.mean(usable[[48, 51, 54, 57]]))
        brow_conf = float(np.mean(usable[self.LEFT_BROW + self.RIGHT_BROW]))
        region_mean = float((eye_conf + mouth_conf + brow_conf) / 3.0)
        region_min = float(min(eye_conf, mouth_conf, brow_conf))
        critical_conf = float((region_min * 0.70) + (region_mean * 0.30))

        return {
            "overall": float(np.mean(usable)),
            "critical": float(critical_conf),
            "eye": eye_conf,
            "mouth": mouth_conf,
            "brow": brow_conf,
        }

    def compute_all_metrics(self, landmarks, confidences=None) -> dict[str, float]:
        """
        Compute resting asymmetry on a single neutral frame.

        Inputs are expected in pixel coordinates so the geometry quality gate can
        reason about face size.
        """

        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape != (68, 2):
            return self._zero_score()

        left_eye_center, right_eye_center = self.get_eye_centroids(landmarks)
        eye_vector = right_eye_center - left_eye_center
        iod = float(np.linalg.norm(eye_vector))
        if iod < 1e-6:
            return self._zero_score()

        face_center = (left_eye_center + right_eye_center) / 2.0
        face_horizontal = eye_vector / iod
        face_vertical = np.array([-face_horizontal[1], face_horizontal[0]], dtype=np.float32)

        left_nose_distance = float(np.linalg.norm(landmarks[self.NOSE_TIP] - left_eye_center))
        right_nose_distance = float(np.linalg.norm(landmarks[self.NOSE_TIP] - right_eye_center))
        eye_balance = abs(left_nose_distance - right_nose_distance) / iod
        nose_tip = landmarks[self.NOSE_TIP]
        nose_offset = abs(float(np.dot(nose_tip - face_center, face_horizontal))) / iod
        pose_context = self._clamp_unit(
            (max(nose_offset, eye_balance) - self.SOFT_POSE_CONTEXT_START)
            / max(self.SOFT_POSE_CONTEXT_LIMIT - self.SOFT_POSE_CONTEXT_START, 1e-6)
        )

        mouth_left = landmarks[self.MOUTH_LEFT]
        mouth_right = landmarks[self.MOUTH_RIGHT]
        mouth_left_vertical = float(np.dot(mouth_left - face_center, face_vertical))
        mouth_right_vertical = float(np.dot(mouth_right - face_center, face_vertical))
        mouth_droop = abs(mouth_left_vertical - mouth_right_vertical) / iod

        mouth_left_horizontal = float(np.dot(mouth_left - face_center, face_horizontal))
        mouth_right_horizontal = float(np.dot(mouth_right - face_center, face_horizontal))
        mouth_width_asym = abs(abs(mouth_left_horizontal) - abs(mouth_right_horizontal)) / iod

        mouth_width_weight = 0.10 * (1.0 - 0.75 * pose_context)
        mouth_droop_weight = 1.0 - mouth_width_weight
        mouth_noise_floor = self.MOUTH_NOISE_FLOOR + 0.006 * pose_context
        mouth_asym_raw = mouth_droop * mouth_droop_weight + mouth_width_asym * mouth_width_weight
        mouth_asym = max(0.0, mouth_asym_raw - mouth_noise_floor)

        left_top = np.mean(landmarks[37:39], axis=0)
        left_bottom = np.mean(landmarks[40:42], axis=0)
        right_top = np.mean(landmarks[43:45], axis=0)
        right_bottom = np.mean(landmarks[46:48], axis=0)

        left_opening = abs(float(np.dot(left_top - left_bottom, face_vertical)))
        right_opening = abs(float(np.dot(right_top - right_bottom, face_vertical)))

        eye_opening_diff = abs(left_opening - right_opening)
        eye_asym_raw = eye_opening_diff / iod
        eye_noise_floor = self.EYE_NOISE_FLOOR + 0.004 * pose_context
        eye_asym = max(0.0, eye_asym_raw - eye_noise_floor)

        left_brow_center = np.mean(landmarks[self.LEFT_BROW], axis=0)
        right_brow_center = np.mean(landmarks[self.RIGHT_BROW], axis=0)
        left_brow_height = abs(float(np.dot(left_brow_center - left_eye_center, face_vertical)))
        right_brow_height = abs(float(np.dot(right_brow_center - right_eye_center, face_vertical)))
        brow_asym_raw = abs(left_brow_height - right_brow_height) / iod
        brow_noise_floor = self.BROW_NOISE_FLOOR + 0.005 * pose_context
        brow_asym = max(0.0, brow_asym_raw - brow_noise_floor)

        valid_landmarks = landmarks[np.any(np.abs(landmarks) > 1e-6, axis=1)]
        if valid_landmarks.size == 0:
            valid_landmarks = landmarks
        min_xy = np.min(valid_landmarks, axis=0)
        max_xy = np.max(valid_landmarks, axis=0)
        face_width_px = float(max_xy[0] - min_xy[0])
        face_height_px = float(max_xy[1] - min_xy[1])
        face_area_px = max(0.0, face_width_px * face_height_px)

        geometry_quality = min(1.0, iod / self.MIN_IOD_PIXELS)
        confidence_summary = self.summarize_confidences(confidences)
        quality = geometry_quality * confidence_summary["overall"]

        if self.debug:
            self.last_debug = {
                "iod": iod,
                "mouth_raw": mouth_asym_raw,
                "mouth": mouth_asym,
                "eye_raw": eye_asym_raw,
                "eye": eye_asym,
                "brow_raw": brow_asym_raw,
                "brow": brow_asym,
                "quality": quality,
                "geometry_quality": geometry_quality,
                "confidence_overall": confidence_summary["overall"],
                "confidence_critical": confidence_summary["critical"],
                "eye_balance": eye_balance,
                "nose_offset": nose_offset,
                "pose_context": pose_context,
                "eye_noise_floor": eye_noise_floor,
                "mouth_noise_floor": mouth_noise_floor,
                "brow_noise_floor": brow_noise_floor,
                "face_width_px": face_width_px,
                "face_height_px": face_height_px,
                "face_area_px": face_area_px,
                "eye_opening_diff": eye_opening_diff,
                "left_opening": left_opening,
                "right_opening": right_opening,
            }

        metrics = self.calculate_scores_from_components(
            eye=eye_asym,
            mouth=mouth_asym,
            brow=brow_asym,
            quality=quality,
        )
        metrics.update(
            {
                "iod": iod,
                "geometry_quality": geometry_quality,
                "confidence_overall": confidence_summary["overall"],
                "confidence_critical": confidence_summary["critical"],
                "confidence_eye": confidence_summary["eye"],
                "confidence_mouth": confidence_summary["mouth"],
                "confidence_brow": confidence_summary["brow"],
                "eye_balance": eye_balance,
                "nose_offset": nose_offset,
                "pose_context": pose_context,
                "eye_noise_floor": eye_noise_floor,
                "mouth_noise_floor": mouth_noise_floor,
                "brow_noise_floor": brow_noise_floor,
                "face_width_px": face_width_px,
                "face_height_px": face_height_px,
                "face_area_px": face_area_px,
            }
        )
        return metrics

    def calculate_scores_from_components(
        self,
        eye: float,
        mouth: float,
        brow: float,
        quality: float = 1.0,
        thresholds: dict[str, float] | None = None,
        multipliers: dict[str, float] | None = None,
    ) -> dict[str, float]:
        return self._calculate_scores(
            eye=float(eye),
            mouth=float(mouth),
            brow=float(brow),
            quality=float(quality),
            thresholds=thresholds,
            multipliers=multipliers,
        )

    def _calculate_scores(
        self,
        eye: float,
        mouth: float,
        brow: float,
        quality: float = 1.0,
        thresholds: dict[str, float] | None = None,
        multipliers: dict[str, float] | None = None,
    ) -> dict[str, float]:
        thresholds = thresholds or {}
        multipliers = multipliers or {}
        quality_clamped = self._clamp_unit(quality)
        penalty_scale = 0.55 + 0.45 * quality_clamped

        eye_threshold = float(thresholds.get("eye", self.EYE_THRESHOLD))
        mouth_threshold = float(thresholds.get("mouth", self.MOUTH_THRESHOLD))
        brow_threshold = float(thresholds.get("brow", self.BROW_THRESHOLD))

        eye_multiplier = max(1.0, float(multipliers.get("eye", self.EYE_MULTIPLIER)) * penalty_scale)
        mouth_multiplier = max(1.0, float(multipliers.get("mouth", self.MOUTH_MULTIPLIER)) * penalty_scale)
        brow_multiplier = max(1.0, float(multipliers.get("brow", self.BROW_MULTIPLIER)) * penalty_scale)

        eye_excess = max(0.0, eye - eye_threshold)
        eye_score = max(0.0, 5.0 - eye_excess * eye_multiplier)

        mouth_excess = max(0.0, mouth - mouth_threshold)
        mouth_score = max(0.0, 5.0 - mouth_excess * mouth_multiplier)

        brow_excess = max(0.0, brow - brow_threshold)
        brow_score = max(0.0, 5.0 - brow_excess * brow_multiplier)

        cheek_score = 5.0
        total = eye_score + mouth_score + brow_score + cheek_score
        sunnybrook_resting = min(20.0, max(0.0, total))

        return {
            "eye_asymmetry": eye,
            "mouth_asymmetry": mouth,
            "brow_asymmetry": brow,
            "eye_score": eye_score,
            "mouth_score": mouth_score,
            "brow_score": brow_score,
            "quality": quality,
            "penalty_scale": penalty_scale,
            "sunnybrook_resting": sunnybrook_resting,
            "total_score": sunnybrook_resting * 5.0,
        }

    def _zero_score(self) -> dict[str, float]:
        return {
            "eye_asymmetry": 0.0,
            "mouth_asymmetry": 0.0,
            "brow_asymmetry": 0.0,
            "eye_score": 5.0,
            "mouth_score": 5.0,
            "brow_score": 5.0,
            "quality": 0.0,
            "sunnybrook_resting": 20.0,
            "total_score": 100.0,
            "iod": 0.0,
            "geometry_quality": 0.0,
            "confidence_overall": 0.0,
            "confidence_critical": 0.0,
            "confidence_eye": 0.0,
            "confidence_mouth": 0.0,
            "confidence_brow": 0.0,
            "eye_balance": 0.0,
            "nose_offset": 0.0,
            "pose_context": 0.0,
            "eye_noise_floor": self.EYE_NOISE_FLOOR,
            "mouth_noise_floor": self.MOUTH_NOISE_FLOOR,
            "brow_noise_floor": self.BROW_NOISE_FLOOR,
            "penalty_scale": 1.0,
            "face_width_px": 0.0,
            "face_height_px": 0.0,
            "face_area_px": 0.0,
        }

    def compute_eye_asymmetry(self, landmarks) -> float:
        metrics = self.compute_all_metrics(landmarks)
        return float(metrics["eye_asymmetry"])

    def compute_mouth_asymmetry(self, landmarks) -> float:
        metrics = self.compute_all_metrics(landmarks)
        return float(metrics["mouth_asymmetry"])

    def compute_brow_asymmetry(self, landmarks) -> float:
        metrics = self.compute_all_metrics(landmarks)
        return float(metrics["brow_asymmetry"])

    def compute_sunnybrook_resting(self, landmarks) -> float:
        metrics = self.compute_all_metrics(landmarks)
        return float(metrics["sunnybrook_resting"])

    def compute_total_asymmetry_score(self, landmarks) -> float:
        metrics = self.compute_all_metrics(landmarks)
        return float(metrics["total_score"])

    def get_clinical_interpretation(self, score: float) -> dict[str, str]:
        if score >= 18:
            return {
                "severity": "Normal",
                "severity_vi": "Binh thuong",
                "recommendation": "No meaningful resting asymmetry",
                "recommendation_vi": "Doi xung tot",
                "color": "#4CAF50",
            }
        if score >= 14:
            return {
                "severity": "Mild",
                "severity_vi": "Nhe",
                "recommendation": "Minor resting asymmetry",
                "recommendation_vi": "Bat doi xung nhe",
                "color": "#8BC34A",
            }
        if score >= 10:
            return {
                "severity": "Moderate",
                "severity_vi": "Trung binh",
                "recommendation": "Noticeable resting asymmetry",
                "recommendation_vi": "Nen danh gia them",
                "color": "#FFC107",
            }
        if score >= 6:
            return {
                "severity": "Marked",
                "severity_vi": "Dang ke",
                "recommendation": "Significant resting asymmetry",
                "recommendation_vi": "Can danh gia y te",
                "color": "#FF9800",
            }
        return {
            "severity": "Severe",
            "severity_vi": "Nghiem trong",
            "recommendation": "Urgent assessment recommended",
            "recommendation_vi": "Can chu y khan cap",
            "color": "#F44336",
        }

    def get_debug_string(self) -> str:
        if not self.last_debug:
            return ""

        debug = self.last_debug
        return (
            f"IOD:{debug['iod']:.0f} "
            f"| Q:{debug['quality']:.2f} "
            f"| C:{debug['confidence_critical']:.2f} "
            f"| P:{debug['nose_offset']:.2f} "
            f"| Y:{debug['pose_context']:.2f} "
            f"| E:{debug['eye']:.3f} "
            f"| M:{debug['mouth']:.3f} "
            f"| B:{debug['brow']:.3f}"
        )

    @staticmethod
    def _clamp_unit(value: float) -> float:
        return float(min(1.0, max(0.0, value)))
