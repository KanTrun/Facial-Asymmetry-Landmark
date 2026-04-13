"""
Realtime fusion for neutral resting-score estimation.

This tracker only accepts stable, high-confidence neutral frames and freezes the
resting score during voluntary protocol movements.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class RestingAssessmentTracker:
    """Fuse several neutral frames into a stable resting score."""

    FUSED_KEYS = (
        "eye_asymmetry",
        "mouth_asymmetry",
        "brow_asymmetry",
        "quality",
        "geometry_quality",
        "confidence_overall",
        "confidence_critical",
        "confidence_eye",
        "confidence_mouth",
        "confidence_brow",
        "iod",
        "eye_balance",
        "nose_offset",
        "face_width_px",
        "face_height_px",
        "face_area_px",
        "face_width_ratio",
        "face_height_ratio",
        "face_area_ratio",
        "pose_context",
        "context_close",
        "context_far",
        "context_pose",
        "context_reliability",
        "context_adjustment_strength",
    )

    def __init__(
        self,
        analyzer,
        history_size: int = 7,
        min_ready_frames: int = 4,
        min_quality: float = 0.40,
        min_overall_confidence: float = 0.45,
        min_critical_confidence: float = 0.30,
        max_frame_shift: float = 0.04,
        max_face_area_ratio: float = 0.46,
        max_face_height_ratio: float = 0.90,
        max_nose_offset: float = 0.16,
        max_eye_balance: float = 0.16,
    ) -> None:
        self.analyzer = analyzer
        self.history_size = int(history_size)
        self.min_ready_frames = int(min_ready_frames)
        self.min_quality = float(min_quality)
        self.min_overall_confidence = float(min_overall_confidence)
        self.min_critical_confidence = float(min_critical_confidence)
        self.max_frame_shift = float(max_frame_shift)
        self.max_face_area_ratio = float(max_face_area_ratio)
        self.max_face_height_ratio = float(max_face_height_ratio)
        self.max_nose_offset = float(max_nose_offset)
        self.max_eye_balance = float(max_eye_balance)

        self.history: deque[dict[str, float]] = deque(maxlen=self.history_size)
        self.current_metrics: dict[str, float] | None = None
        self.last_frame_landmarks: np.ndarray | None = None

    def reset(self) -> None:
        self.history.clear()
        self.current_metrics = None
        self.last_frame_landmarks = None

    @property
    def is_ready(self) -> bool:
        return len(self.history) >= self.min_ready_frames

    def snapshot(self) -> dict[str, float] | None:
        if self.current_metrics is None:
            return None
        return dict(self.current_metrics)

    def update(
        self,
        landmarks_pixels,
        confidences=None,
        allow_update: bool = True,
        frame_shape=None,
    ) -> dict[str, float]:
        landmarks_pixels = np.asarray(landmarks_pixels, dtype=np.float32)
        candidate = self.analyzer.compute_all_metrics(landmarks_pixels, confidences=confidences)
        candidate.update(self._compute_frame_coverage(landmarks_pixels, frame_shape))
        candidate = self._apply_context_adjustment(candidate)
        shift_norm = self._compute_shift_norm(landmarks_pixels)

        accept_frame, hold_reason = self._should_accept(candidate, shift_norm, allow_update)
        if accept_frame:
            self.history.append(candidate)
            self.current_metrics = self._aggregate_history()
            state = "stable" if self.is_ready else "warming_up"
            reason = ""
        else:
            state = "frozen" if not allow_update else ("holding" if self.current_metrics is not None else "warming_up")
            reason = hold_reason

        base_metrics = dict(self.current_metrics or self.analyzer._zero_score())
        decorated = self._decorate_metrics(
            base_metrics=base_metrics,
            candidate_metrics=candidate,
            state=state,
            accepted=accept_frame,
            shift_norm=shift_norm,
            hold_reason=reason,
        )
        self.last_frame_landmarks = landmarks_pixels.copy()
        return decorated

    def _should_accept(
        self,
        candidate: dict[str, float],
        shift_norm: float,
        allow_update: bool,
    ) -> tuple[bool, str]:
        if not allow_update:
            return False, "resting score frozen from neutral phase"
        if candidate.get("quality", 0.0) < self.min_quality:
            return False, "low face quality"
        if candidate.get("confidence_overall", 0.0) < self.min_overall_confidence:
            return False, "low overall landmark confidence"
        if candidate.get("confidence_critical", 0.0) < self.min_critical_confidence:
            return False, "low eye or mouth confidence"
        if candidate.get("face_area_ratio", 0.0) > self.max_face_area_ratio:
            return False, "move slightly farther from camera"
        if candidate.get("face_height_ratio", 0.0) > self.max_face_height_ratio:
            return False, "move slightly farther from camera"
        if candidate.get("nose_offset", 0.0) > self.max_nose_offset:
            return False, "face not frontal enough"
        if candidate.get("eye_balance", 0.0) > self.max_eye_balance:
            return False, "face not frontal enough"
        if shift_norm > self.max_frame_shift:
            return False, "face not stable enough"
        return True, ""

    def _aggregate_history(self) -> dict[str, float]:
        if not self.history:
            return self.analyzer._zero_score()

        fused_components = {}
        for key in self.FUSED_KEYS:
            fused_components[key] = float(np.median([entry.get(key, 0.0) for entry in self.history]))

        fused_metrics = self.analyzer.calculate_scores_from_components(
            eye=fused_components["eye_asymmetry"],
            mouth=fused_components["mouth_asymmetry"],
            brow=fused_components["brow_asymmetry"],
            quality=fused_components["quality"],
        )
        fused_metrics.update(fused_components)
        return self._apply_context_adjustment(fused_metrics)

    def _apply_context_adjustment(self, candidate: dict[str, float]) -> dict[str, float]:
        raw_total_score = float(candidate.get("total_score", 0.0))
        raw_resting = float(candidate.get("sunnybrook_resting", 0.0))
        context = self._infer_capture_context(candidate)

        thresholds = {
            "eye": self.analyzer.EYE_THRESHOLD
            + (0.004 * context["context_close"])
            + (0.008 * context["context_pose"])
            + (0.004 * context["context_far"]),
            "mouth": self.analyzer.MOUTH_THRESHOLD
            + (0.006 * context["context_close"])
            + (0.006 * context["context_pose"])
            + (0.004 * context["context_far"]),
            "brow": self.analyzer.BROW_THRESHOLD
            + (0.003 * context["context_close"])
            + (0.009 * context["context_pose"])
            + (0.005 * context["context_far"]),
        }
        multipliers = {
            "eye": self.analyzer.EYE_MULTIPLIER
            * max(0.78, 1.0 - (0.12 * context["context_adjustment_strength"])),
            "mouth": self.analyzer.MOUTH_MULTIPLIER
            * max(0.74, 1.0 - (0.18 * max(context["context_close"], context["context_pose"]))),
            "brow": self.analyzer.BROW_MULTIPLIER
            * max(0.76, 1.0 - (0.16 * max(context["context_pose"], context["context_far"]))),
        }

        adjusted = self.analyzer.calculate_scores_from_components(
            eye=float(candidate.get("eye_asymmetry", 0.0)),
            mouth=float(candidate.get("mouth_asymmetry", 0.0)),
            brow=float(candidate.get("brow_asymmetry", 0.0)),
            quality=float(candidate.get("quality", 1.0)),
            thresholds=thresholds,
            multipliers=multipliers,
        )

        candidate["raw_total_score"] = raw_total_score
        candidate["raw_sunnybrook_resting"] = raw_resting
        candidate.update(adjusted)
        candidate.update(context)
        candidate["score_adjustment_active"] = context["context_adjustment_strength"] >= 0.15
        candidate["score_adjustment_delta"] = float(candidate.get("total_score", 0.0) - raw_total_score)
        return candidate

    def _infer_capture_context(self, candidate: dict[str, float]) -> dict[str, float]:
        face_area_ratio = float(candidate.get("face_area_ratio", 0.0))
        geometry_quality = float(candidate.get("geometry_quality", 0.0))
        nose_offset = float(candidate.get("nose_offset", 0.0))
        eye_balance = float(candidate.get("eye_balance", 0.0))
        pose_context = float(candidate.get("pose_context", 0.0))

        close_signal = self._clamp_unit(
            (face_area_ratio - 0.24) / max(self.max_face_area_ratio - 0.24, 1e-6)
        )
        far_signal = max(
            self._clamp_unit((0.10 - face_area_ratio) / 0.08),
            self._clamp_unit((0.78 - geometry_quality) / 0.34),
        )
        pose_signal = max(
            pose_context,
            self._clamp_unit((nose_offset - 0.05) / max(self.max_nose_offset - 0.05, 1e-6)),
            self._clamp_unit((eye_balance - 0.05) / max(self.max_eye_balance - 0.05, 1e-6)),
        )

        strength = max(close_signal, far_signal, pose_signal)
        reliability = 1.0 - (0.35 * strength)

        if strength < 0.15:
            label = "frontal-good"
        elif close_signal >= far_signal and close_signal >= pose_signal:
            label = "close-face"
        elif far_signal >= pose_signal:
            label = "far-face"
        else:
            label = "mild-pose"

        return {
            "capture_context": label,
            "context_close": close_signal,
            "context_far": far_signal,
            "context_pose": pose_signal,
            "context_reliability": reliability,
            "context_adjustment_strength": strength,
        }

    def _compute_shift_norm(self, landmarks_pixels: np.ndarray) -> float:
        if self.last_frame_landmarks is None:
            return 0.0

        iod = max(self.analyzer.calculate_iod(landmarks_pixels), 1e-6)
        per_landmark_shift = np.linalg.norm(landmarks_pixels - self.last_frame_landmarks, axis=1)
        return float(np.percentile(per_landmark_shift, 75) / iod)

    def _compute_frame_coverage(self, landmarks_pixels: np.ndarray, frame_shape) -> dict[str, float]:
        if frame_shape is None:
            return {
                "face_width_ratio": 0.0,
                "face_height_ratio": 0.0,
                "face_area_ratio": 0.0,
            }

        frame_height = max(float(frame_shape[0]), 1.0)
        frame_width = max(float(frame_shape[1]), 1.0)
        valid_landmarks = landmarks_pixels[np.any(np.abs(landmarks_pixels) > 1e-6, axis=1)]
        if valid_landmarks.size == 0:
            valid_landmarks = landmarks_pixels
        min_xy = np.min(valid_landmarks, axis=0)
        max_xy = np.max(valid_landmarks, axis=0)
        face_width = float(max_xy[0] - min_xy[0])
        face_height = float(max_xy[1] - min_xy[1])
        face_area = max(0.0, face_width * face_height)
        frame_area = frame_width * frame_height
        return {
            "face_width_ratio": face_width / frame_width,
            "face_height_ratio": face_height / frame_height,
            "face_area_ratio": face_area / frame_area,
        }

    def _decorate_metrics(
        self,
        base_metrics: dict[str, float],
        candidate_metrics: dict[str, float],
        state: str,
        accepted: bool,
        shift_norm: float,
        hold_reason: str,
    ) -> dict[str, float]:
        metrics = dict(base_metrics)
        metrics["candidate_total_score"] = candidate_metrics.get("total_score", metrics.get("total_score", 0.0))
        metrics["candidate_sunnybrook_resting"] = candidate_metrics.get(
            "sunnybrook_resting", metrics.get("sunnybrook_resting", 0.0)
        )
        metrics["candidate_eye_asymmetry"] = candidate_metrics.get("eye_asymmetry", 0.0)
        metrics["candidate_mouth_asymmetry"] = candidate_metrics.get("mouth_asymmetry", 0.0)
        metrics["candidate_brow_asymmetry"] = candidate_metrics.get("brow_asymmetry", 0.0)
        metrics["display_score_ready"] = self.is_ready
        metrics["resting_state"] = state
        metrics["resting_ready"] = self.is_ready
        metrics["resting_samples"] = len(self.history)
        metrics["resting_required_samples"] = self.min_ready_frames
        metrics["resting_frame_accepted"] = accepted
        metrics["resting_shift_norm"] = shift_norm
        metrics["resting_hold_reason"] = hold_reason
        metrics["quality"] = candidate_metrics.get("quality", metrics.get("quality", 0.0))
        metrics["geometry_quality"] = candidate_metrics.get("geometry_quality", metrics.get("geometry_quality", 0.0))
        metrics["confidence_overall"] = candidate_metrics.get(
            "confidence_overall", metrics.get("confidence_overall", 0.0)
        )
        metrics["confidence_critical"] = candidate_metrics.get(
            "confidence_critical", metrics.get("confidence_critical", 0.0)
        )
        metrics["confidence_eye"] = candidate_metrics.get("confidence_eye", metrics.get("confidence_eye", 0.0))
        metrics["confidence_mouth"] = candidate_metrics.get(
            "confidence_mouth", metrics.get("confidence_mouth", 0.0)
        )
        metrics["confidence_brow"] = candidate_metrics.get("confidence_brow", metrics.get("confidence_brow", 0.0))
        metrics["iod"] = candidate_metrics.get("iod", metrics.get("iod", 0.0))
        metrics["eye_balance"] = candidate_metrics.get("eye_balance", 0.0)
        metrics["nose_offset"] = candidate_metrics.get("nose_offset", 0.0)
        metrics["face_width_px"] = candidate_metrics.get("face_width_px", 0.0)
        metrics["face_height_px"] = candidate_metrics.get("face_height_px", 0.0)
        metrics["face_area_px"] = candidate_metrics.get("face_area_px", 0.0)
        metrics["face_width_ratio"] = candidate_metrics.get("face_width_ratio", 0.0)
        metrics["face_height_ratio"] = candidate_metrics.get("face_height_ratio", 0.0)
        metrics["face_area_ratio"] = candidate_metrics.get("face_area_ratio", 0.0)
        metrics["pose_context"] = candidate_metrics.get("pose_context", metrics.get("pose_context", 0.0))
        metrics["capture_context"] = candidate_metrics.get("capture_context", "frontal-good")
        metrics["context_close"] = candidate_metrics.get("context_close", 0.0)
        metrics["context_far"] = candidate_metrics.get("context_far", 0.0)
        metrics["context_pose"] = candidate_metrics.get("context_pose", 0.0)
        metrics["context_reliability"] = candidate_metrics.get("context_reliability", 1.0)
        metrics["context_adjustment_strength"] = candidate_metrics.get("context_adjustment_strength", 0.0)
        metrics["raw_total_score"] = candidate_metrics.get("raw_total_score", metrics.get("raw_total_score", 0.0))
        metrics["raw_sunnybrook_resting"] = candidate_metrics.get(
            "raw_sunnybrook_resting", metrics.get("raw_sunnybrook_resting", 0.0)
        )
        metrics["score_adjustment_active"] = candidate_metrics.get("score_adjustment_active", False)
        metrics["score_adjustment_delta"] = candidate_metrics.get("score_adjustment_delta", 0.0)
        metrics["resting_message"] = self._build_status_message(state, hold_reason)
        return metrics

    def _build_status_message(self, state: str, hold_reason: str) -> str:
        if state == "stable":
            return "Neutral score stable"
        if state == "warming_up":
            if hold_reason:
                return f"Calibrating neutral baseline: {hold_reason}"
            return f"Calibrating neutral baseline ({len(self.history)}/{self.min_ready_frames} accepted frames)"
        if state == "holding" and hold_reason:
            return f"Holding last stable resting score: {hold_reason}"
        if state == "frozen":
            return "Resting score frozen from neutral phase during guided movements"
        return "Resting score unavailable"

    @staticmethod
    def _clamp_unit(value: float) -> float:
        return float(min(1.0, max(0.0, value)))
