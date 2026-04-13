"""
Asymmetry visualization tools for the real-time demo.

The live webcam path needs a lighter rendering mode than offline/demo screenshots,
so this module supports both full overlays and compact runtime overlays.
"""

from __future__ import annotations

import cv2
import numpy as np


class AsymmetryVisualizer:
    """Visualization helpers for facial asymmetry analysis."""

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.colors = {
            "symmetric": (0, 255, 0),
            "mild": (255, 255, 0),
            "moderate": (255, 165, 0),
            "severe": (255, 0, 0),
        }

    def draw_landmarks(self, image, landmarks, confidences=None, show_indices=False):
        """Draw 68 facial landmarks on a BGR image."""
        vis_img = image.copy()
        height, width = vis_img.shape[:2]

        for index, (x_coord, y_coord) in enumerate(landmarks):
            if x_coord < 0 or y_coord < 0 or x_coord >= width or y_coord >= height:
                continue

            if confidences is not None and confidences[index] < 0.5:
                color = (128, 128, 128)
                radius = 1
            else:
                color = (0, 255, 0)
                radius = 2

            x_int = int(x_coord)
            y_int = int(y_coord)
            cv2.circle(vis_img, (x_int, y_int), radius, color, -1)

            if show_indices:
                cv2.putText(
                    vis_img,
                    str(index),
                    (x_int + 5, y_int - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (255, 255, 255),
                    1,
                )

        return vis_img

    def draw_asymmetry_regions(self, image, landmarks, metrics):
        """Draw region markers using asymmetry-derived colors."""
        vis_img = image.copy()

        eye_color = self._score_to_color(metrics.get("eye_score", 5.0))
        mouth_color = self._score_to_color(metrics.get("mouth_score", 5.0))
        brow_color = self._score_to_color(metrics.get("brow_score", 5.0))

        left_eye_center = np.mean(landmarks[self.analyzer.LEFT_EYE], axis=0).astype(int)
        right_eye_center = np.mean(landmarks[self.analyzer.RIGHT_EYE], axis=0).astype(int)
        left_brow_center = np.mean(landmarks[self.analyzer.LEFT_BROW], axis=0).astype(int)
        right_brow_center = np.mean(landmarks[self.analyzer.RIGHT_BROW], axis=0).astype(int)
        left_mouth = landmarks[self.analyzer.MOUTH_LEFT].astype(int)
        right_mouth = landmarks[self.analyzer.MOUTH_RIGHT].astype(int)

        cv2.circle(vis_img, tuple(left_eye_center), 11, eye_color, 1)
        cv2.circle(vis_img, tuple(right_eye_center), 11, eye_color, 1)
        cv2.circle(vis_img, tuple(left_mouth), 9, mouth_color, 1)
        cv2.circle(vis_img, tuple(right_mouth), 9, mouth_color, 1)
        cv2.circle(vis_img, tuple(left_brow_center), 9, brow_color, 1)
        cv2.circle(vis_img, tuple(right_brow_center), 9, brow_color, 1)

        return vis_img

    def generate_heatmap(self, image, landmarks, metrics):
        """Blend a lightweight region overlay with the original image."""
        overlay = self.draw_asymmetry_regions(image.copy(), landmarks, metrics)
        return cv2.addWeighted(overlay, 0.55, image, 0.45, 0)

    def create_clinical_report_overlay(self, image, metrics):
        """Draw a bottom summary card on the frame."""
        vis_img = image.copy()
        height, width = vis_img.shape[:2]
        interpretation = self.analyzer.get_clinical_interpretation(metrics["sunnybrook_resting"])
        display_score = float(metrics.get("display_total_score", metrics.get("total_score", 0.0)))
        display_severity = metrics.get("display_severity", interpretation["severity"])
        display_color = metrics.get("display_color", interpretation.get("color", "#FFFFFF"))
        assessment_mode = metrics.get("display_assessment_mode", "resting_only")
        worst_movement = metrics.get("display_worst_movement")

        overlay = vis_img.copy()
        cv2.rectangle(overlay, (10, height - 125), (width - 10, height - 10), (0, 0, 0), -1)
        vis_img = cv2.addWeighted(overlay, 0.65, vis_img, 0.35, 0)

        summary_lines = [
            f"{'Composite' if assessment_mode == 'resting_plus_voluntary' else 'Resting'}: {display_score:.0f}/100 ({display_severity})",
            (
                f"Eye: {metrics.get('eye_score', 0):.1f}/5 | "
                f"Mouth: {metrics.get('mouth_score', 0):.1f}/5 | "
                f"Brow: {metrics.get('brow_score', 0):.1f}/5"
            ),
            (
                f"Raw asymmetry: E={metrics['eye_asymmetry']:.3f} "
                f"M={metrics['mouth_asymmetry']:.3f} B={metrics['brow_asymmetry']:.3f}"
            ),
        ]
        if assessment_mode == "resting_plus_voluntary" and worst_movement:
            summary_lines[1] = f"Worst validated movement: {str(worst_movement).replace('_', ' ')}"

        y_offset = height - 100
        for line in summary_lines:
            cv2.putText(
                vis_img,
                line,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )
            y_offset += 25

        severity_color = self._hex_to_bgr(display_color)
        cv2.rectangle(vis_img, (20, y_offset), (width - 20, y_offset + 26), severity_color, -1)
        recommendation = metrics.get("display_recommendation_vi") or interpretation.get(
            "recommendation_vi"
        ) or interpretation.get("recommendation", "")
        cv2.putText(
            vis_img,
            recommendation,
            (26, y_offset + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
        )
        return vis_img

    def draw_runtime_status(self, image, metrics, smooth_label="", debug_text=""):
        """Draw a compact top-left HUD for realtime use."""
        vis_img = image.copy()
        score_ready = bool(metrics.get("display_score_ready", metrics.get("resting_ready", True)))
        if score_ready:
            assessment_mode = metrics.get("display_assessment_mode", "resting_only")
            if assessment_mode == "awaiting_voluntary_evidence":
                pending_state = str(metrics.get("display_pending_state", "transition")).replace("_", " ")
                lines = [
                    "Awaiting voluntary evidence",
                    f"Phase: {pending_state}",
                ]
            else:
                headline_score = float(metrics.get("display_total_score", metrics.get("total_score", 0.0)))
                lines = [
                    f"{'Composite' if assessment_mode == 'resting_plus_voluntary' else 'Score'}: {headline_score:.0f}/100",
                ]
            if assessment_mode == "resting_plus_voluntary":
                severity = metrics.get("display_severity", str(metrics.get("display_overall_severity", "")).title())
                worst_movement = metrics.get("display_worst_movement")
                if worst_movement:
                    lines.append(f"{severity}: via {str(worst_movement).replace('_', ' ')}")
            lines.append(smooth_label or "Raw Phase 04 overlay")
        else:
            lines = [
                "Calibrating neutral baseline",
                metrics.get("resting_message", "Keep face relaxed, frontal, and steady"),
            ]
            if smooth_label:
                lines.append(smooth_label)
        if debug_text:
            lines.append(debug_text)

        panel_height = 18 + (len(lines) * 24)
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (10, 10), (420, panel_height), (0, 0, 0), -1)
        vis_img = cv2.addWeighted(overlay, 0.45, vis_img, 0.55, 0)

        y_offset = 32
        for index, line in enumerate(lines):
            font_scale = 0.58 if index < 2 else 0.42
            thickness = 2 if index == 0 else 1
            color = (255, 255, 255) if index == 0 else (0, 255, 255)
            if not score_ready and index == 0:
                color = (0, 215, 255)
            if index >= 2:
                color = (215, 215, 215)
            cv2.putText(
                vis_img,
                line,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
            )
            y_offset += 24

        return vis_img

    def create_comparison_view(self, image, landmarks, metrics):
        """Create a side-by-side comparison hint view."""
        height, width = image.shape[:2]
        vis_img = self.draw_landmarks(image, landmarks)
        vis_img = self.draw_asymmetry_regions(vis_img, landmarks, metrics)

        center_x = width // 2
        cv2.line(vis_img, (center_x, 0), (center_x, height), (0, 255, 255), 2)
        cv2.putText(vis_img, "LEFT", (center_x - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(vis_img, "RIGHT", (center_x + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        return vis_img

    def create_full_visualization(
        self,
        image,
        landmarks,
        metrics,
        confidences=None,
        smooth_label="",
        debug_text="",
        compact_mode=False,
        show_heatmap=True,
        show_report=True,
    ):
        """
        Create a full or compact visualization.

        The Gradio webcam path should prefer `compact_mode=True`, `show_heatmap=False`,
        and `show_report=False` to avoid expensive full-frame redraws every callback.
        """
        vis_img = self.draw_landmarks(image, landmarks, confidences)

        if show_heatmap:
            vis_img = self.generate_heatmap(vis_img, landmarks, metrics)
        else:
            vis_img = self.draw_asymmetry_regions(vis_img, landmarks, metrics)

        if show_report and not compact_mode:
            vis_img = self.create_clinical_report_overlay(vis_img, metrics)

        if compact_mode or smooth_label or debug_text:
            vis_img = self.draw_runtime_status(vis_img, metrics, smooth_label, debug_text)

        return vis_img

    def _score_to_color(self, score):
        if score >= 4.5:
            return self.colors["symmetric"]
        if score >= 3.0:
            return self.colors["mild"]
        if score >= 1.5:
            return self.colors["moderate"]
        return self.colors["severe"]

    def _hex_to_bgr(self, color_value):
        if isinstance(color_value, str) and color_value.startswith("#") and len(color_value) == 7:
            red = int(color_value[1:3], 16)
            green = int(color_value[3:5], 16)
            blue = int(color_value[5:7], 16)
            return blue, green, red
        return 255, 255, 255
