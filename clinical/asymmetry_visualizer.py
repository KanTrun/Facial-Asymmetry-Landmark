"""
Asymmetry visualization tools for real-time demo.

Provides heatmap generation, landmark overlay, and clinical reporting
for the Gradio/Streamlit demo interface.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


class AsymmetryVisualizer:
    """
    Real-time asymmetry visualization for demo applications.

    Features:
    - Landmark overlay with asymmetry color coding
    - Asymmetry heatmap generation
    - Clinical interpretation display
    - Left-right comparison overlays
    """

    def __init__(self, analyzer):
        """
        Initialize visualizer.

        Args:
            analyzer: AsymmetryAnalyzer instance
        """
        self.analyzer = analyzer

        # Color map for asymmetry severity
        self.colors = {
            'symmetric': (0, 255, 0),      # Green
            'mild': (255, 255, 0),          # Yellow
            'moderate': (255, 165, 0),      # Orange
            'severe': (255, 0, 0)           # Red
        }

    def draw_landmarks(self, image, landmarks, confidences=None, show_indices=False):
        """
        Draw 68 facial landmarks on image.

        Args:
            image: BGR image (H, W, 3)
            landmarks: (68, 2) pixel coordinates
            confidences: (68,) optional confidence scores
            show_indices: bool, show landmark numbers
        Returns:
            annotated_image: BGR image with landmarks
        """
        vis_img = image.copy()
        h, w = image.shape[:2]

        for i, (x, y) in enumerate(landmarks):
            # Skip invalid coordinates
            if x < 0 or y < 0 or x >= w or y >= h:
                continue

            # Color based on confidence if available
            if confidences is not None and confidences[i] < 0.5:
                color = (128, 128, 128)  # Gray for low confidence
                radius = 2
            else:
                color = (0, 255, 0)  # Green for good landmarks
                radius = 3

            cv2.circle(vis_img, (int(x), int(y)), radius, color, -1)

            if show_indices:
                cv2.putText(vis_img, str(i), (int(x) + 5, int(y) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return vis_img

    def draw_asymmetry_regions(self, image, landmarks, metrics):
        """
        Color-code facial regions by asymmetry severity.

        Args:
            image: BGR image
            landmarks: (68, 2) pixel coordinates
            metrics: dict from analyzer.compute_all_metrics()
        Returns:
            annotated_image: BGR image with region overlays
        """
        vis_img = image.copy()

        # Determine colors based on asymmetry scores
        eye_color = self._asymmetry_to_color(metrics['eye_asymmetry'])
        mouth_color = self._asymmetry_to_color(metrics['mouth_asymmetry'])
        brow_color = self._asymmetry_to_color(metrics['brow_asymmetry'])

        # Draw region indicators
        # Left eye
        left_eye_center = np.mean(landmarks[self.analyzer.LEFT_EYE], axis=0).astype(int)
        cv2.circle(vis_img, tuple(left_eye_center), 15, eye_color, 3)

        # Right eye
        right_eye_center = np.mean(landmarks[self.analyzer.RIGHT_EYE], axis=0).astype(int)
        cv2.circle(vis_img, tuple(right_eye_center), 15, eye_color, 3)

        # Mouth corners
        left_mouth = landmarks[self.analyzer.MOUTH_LEFT].astype(int)
        right_mouth = landmarks[self.analyzer.MOUTH_RIGHT].astype(int)
        cv2.circle(vis_img, tuple(left_mouth), 12, mouth_color, 3)
        cv2.circle(vis_img, tuple(right_mouth), 12, mouth_color, 3)

        # Brows
        left_brow_center = np.mean(landmarks[self.analyzer.LEFT_BROW], axis=0).astype(int)
        right_brow_center = np.mean(landmarks[self.analyzer.RIGHT_BROW], axis=0).astype(int)
        cv2.circle(vis_img, tuple(left_brow_center), 12, brow_color, 3)
        cv2.circle(vis_img, tuple(right_brow_center), 12, brow_color, 3)

        return vis_img

    def _asymmetry_to_color(self, asymmetry_value):
        """
        Map asymmetry value to color.

        Args:
            asymmetry_value: float (0-1, higher = more asymmetric)
        Returns:
            BGR color tuple
        """
        if asymmetry_value < 0.05:
            return self.colors['symmetric']
        elif asymmetry_value < 0.10:
            return self.colors['mild']
        elif asymmetry_value < 0.20:
            return self.colors['moderate']
        else:
            return self.colors['severe']

    def generate_heatmap(self, image, landmarks, metrics):
        """
        Generate asymmetry heatmap overlay.

        Args:
            image: BGR image
            landmarks: (68, 2) pixel coordinates
            metrics: dict from analyzer.compute_all_metrics()
        Returns:
            heatmap_image: BGR image with heatmap overlay
        """
        vis_img = image.copy()

        # Create semi-transparent overlay
        overlay = image.copy()

        # Draw colored regions based on asymmetry
        overlay = self.draw_asymmetry_regions(overlay, landmarks, metrics)

        # Blend with original
        alpha = 0.4
        vis_img = cv2.addWeighted(overlay, alpha, vis_img, 1 - alpha, 0)

        return vis_img

    def create_clinical_report_overlay(self, image, metrics):
        """
        Add clinical interpretation text overlay to image.

        Args:
            image: BGR image
            metrics: dict from analyzer.compute_all_metrics()
        Returns:
            annotated_image: BGR image with text overlay
        """
        vis_img = image.copy()
        h, w = image.shape[:2]

        # Get clinical interpretation
        interp = self.analyzer.get_clinical_interpretation(metrics['sunnybrook_resting'])

        # Semi-transparent background for text
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (10, h - 150), (w - 10, h - 10), (0, 0, 0), -1)
        vis_img = cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0)

        # Text content
        y_offset = h - 130
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        # Sunnybrook score
        cv2.putText(vis_img, f"Sunnybrook Score: {metrics['sunnybrook_resting']:.1f}/20",
                   (20, y_offset), font, font_scale, (255, 255, 255), thickness)

        # Total score
        y_offset += 30
        cv2.putText(vis_img, f"Total Score: {metrics['total_score']:.1f}/100",
                   (20, y_offset), font, font_scale, (255, 255, 255), thickness)

        # Severity
        y_offset += 30
        color_bgr = self._severity_to_bgr_color(interp['color'])
        cv2.putText(vis_img, f"Status: {interp['severity']}",
                   (20, y_offset), font, font_scale, color_bgr, thickness)

        # Recommendation
        y_offset += 30
        cv2.putText(vis_img, interp['recommendation'],
                   (20, y_offset), font, font_scale - 0.1, (200, 200, 200), thickness - 1)

        return vis_img

    def _severity_to_bgr_color(self, color_name):
        """Convert color name to BGR tuple."""
        color_map = {
            'green': (0, 255, 0),
            'yellow': (0, 255, 255),
            'orange': (0, 165, 255),
            'red': (0, 0, 255)
        }
        return color_map.get(color_name, (255, 255, 255))

    def create_comparison_view(self, image, landmarks, metrics):
        """
        Create side-by-side left-right comparison.

        Args:
            image: BGR image
            landmarks: (68, 2) pixel coordinates
            metrics: dict from analyzer.compute_all_metrics()
        Returns:
            comparison_image: BGR image with split view
        """
        h, w = image.shape[:2]
        vis_img = image.copy()

        # Draw vertical line down center
        center_x = w // 2
        cv2.line(vis_img, (center_x, 0), (center_x, h), (0, 255, 255), 2)

        # Add labels
        cv2.putText(vis_img, "LEFT", (center_x - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(vis_img, "RIGHT", (center_x + 20, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Draw landmarks
        vis_img = self.draw_landmarks(vis_img, landmarks)

        # Add asymmetry overlay
        vis_img = self.draw_asymmetry_regions(vis_img, landmarks, metrics)

        return vis_img

    def create_full_visualization(self, image, landmarks, metrics, confidences=None):
        """
        Create comprehensive visualization with all overlays.

        Args:
            image: BGR image
            landmarks: (68, 2) pixel coordinates
            metrics: dict from analyzer.compute_all_metrics()
            confidences: (68,) optional confidence scores
        Returns:
            vis_image: Fully annotated BGR image
        """
        # Draw landmarks
        vis_img = self.draw_landmarks(image, landmarks, confidences)

        # Add asymmetry heatmap
        vis_img = self.generate_heatmap(vis_img, landmarks, metrics)

        # Add clinical report overlay
        vis_img = self.create_clinical_report_overlay(vis_img, metrics)

        # Add FPS counter placeholder (will be filled by demo app)
        cv2.putText(vis_img, "FPS: --", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return vis_img
