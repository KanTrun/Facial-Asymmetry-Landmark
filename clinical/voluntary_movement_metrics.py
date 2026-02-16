"""
Voluntary movement asymmetry metrics for stroke/CN VII palsy detection.

Analyzes asymmetry during smile, eye closure, and frown movements
by comparing voluntary movement landmarks against resting baseline.

Clinical application: Gold standard for cranial nerve VII palsy diagnosis.
"""

import numpy as np


class VoluntaryMovementAnalyzer:
    """
    Analyze asymmetry during voluntary facial movements.

    Compares movement landmarks against resting baseline to detect
    cranial nerve VII palsy indicators (stroke, Bell's palsy).

    Movement Types:
    - SMILE: Mouth corner elevation asymmetry
    - EYE_CLOSURE: Palpebral fissure reduction asymmetry
    - FROWN: Eyebrow depression asymmetry

    Scoring:
    - Asymmetry ratio: abs(left_change - right_change) / IOD
    - Severity: normal <5%, mild 5-10%, moderate 10-20%, severe >20%
    """

    def __init__(self):
        """Initialize analyzer with landmark indices (68-point iBUG format)."""
        # Eye landmarks
        self.LEFT_EYE_UPPER = [37, 38]
        self.LEFT_EYE_LOWER = [41, 40]
        self.RIGHT_EYE_UPPER = [43, 44]
        self.RIGHT_EYE_LOWER = [47, 46]

        # Mouth landmarks
        self.MOUTH_LEFT_CORNER = 48
        self.MOUTH_RIGHT_CORNER = 54

        # Brow landmarks
        self.LEFT_BROW = list(range(17, 22))
        self.RIGHT_BROW = list(range(22, 27))

        # Reference points for IOD
        self.LEFT_EYE_OUTER = 36
        self.RIGHT_EYE_OUTER = 45

    def _calculate_iod(self, landmarks):
        """Calculate inter-ocular distance for normalization."""
        return np.linalg.norm(landmarks[self.LEFT_EYE_OUTER] - landmarks[self.RIGHT_EYE_OUTER])

    def _palpebral_fissure_height(self, landmarks, eye='left'):
        """Calculate eye opening height (palpebral fissure)."""
        if eye == 'left':
            upper = landmarks[self.LEFT_EYE_UPPER].mean(axis=0)
            lower = landmarks[self.LEFT_EYE_LOWER].mean(axis=0)
        else:
            upper = landmarks[self.RIGHT_EYE_UPPER].mean(axis=0)
            lower = landmarks[self.RIGHT_EYE_LOWER].mean(axis=0)

        return abs(upper[1] - lower[1])

    def classify_severity(self, asymmetry_ratio):
        """
        Classify asymmetry severity based on thresholds.

        Thresholds (IOD-normalized):
        - Normal: <0.05 (<5%)
        - Mild: 0.05-0.10 (5-10%)
        - Moderate: 0.10-0.20 (10-20%)
        - Severe: >0.20 (>20%)

        Args:
            asymmetry_ratio: float

        Returns:
            str: normal/mild/moderate/severe
        """
        if asymmetry_ratio < 0.05:
            return 'normal'
        elif asymmetry_ratio < 0.10:
            return 'mild'
        elif asymmetry_ratio < 0.20:
            return 'moderate'
        else:
            return 'severe'

    def determine_affected_side(self, left_change, right_change):
        """
        Determine which side is affected (less movement).

        Args:
            left_change: float, magnitude of left side movement
            right_change: float, magnitude of right side movement

        Returns:
            str: left/right/symmetric
        """
        diff = abs(left_change - right_change)
        if diff < 0.05:  # Within 5% is symmetric
            return 'symmetric'
        elif left_change < right_change:
            return 'left'  # Left side weaker
        else:
            return 'right'  # Right side weaker

    def compute_smile_asymmetry(self, baseline_landmarks, smile_landmarks):
        """
        Smile asymmetry: mouth corner elevation difference.

        Measures:
        - Left corner elevation: baseline_y - smile_y (negative = upward)
        - Right corner elevation: baseline_y - smile_y
        - Asymmetry: abs(left_elevation - right_elevation) / IOD

        Args:
            baseline_landmarks: (68, 2) resting landmarks
            smile_landmarks: (68, 2) smiling landmarks

        Returns:
            dict:
                - asymmetry_ratio: float (0-1, higher = more asymmetric)
                - left_elevation: float (IOD-normalized)
                - right_elevation: float (IOD-normalized)
                - severity: str (normal/mild/moderate/severe)
                - affected_side: str (left/right/symmetric)
        """
        # Calculate IOD
        iod = self._calculate_iod(baseline_landmarks)
        if iod < 1e-6:
            return self._null_result()

        # Left corner elevation
        left_baseline_y = baseline_landmarks[self.MOUTH_LEFT_CORNER][1]
        left_smile_y = smile_landmarks[self.MOUTH_LEFT_CORNER][1]
        left_elevation = (left_baseline_y - left_smile_y) / iod

        # Right corner elevation
        right_baseline_y = baseline_landmarks[self.MOUTH_RIGHT_CORNER][1]
        right_smile_y = smile_landmarks[self.MOUTH_RIGHT_CORNER][1]
        right_elevation = (right_baseline_y - right_smile_y) / iod

        # Asymmetry ratio
        asymmetry_ratio = abs(left_elevation - right_elevation)

        return {
            'asymmetry_ratio': asymmetry_ratio,
            'left_elevation': left_elevation,
            'right_elevation': right_elevation,
            'severity': self.classify_severity(asymmetry_ratio),
            'affected_side': self.determine_affected_side(left_elevation, right_elevation)
        }

    def compute_eye_closure_asymmetry(self, baseline_landmarks, closure_landmarks):
        """
        Eye closure asymmetry: palpebral fissure height reduction difference.

        Measures:
        - Left fissure baseline: distance between upper/lower lid landmarks
        - Left fissure closed: distance during closure
        - Left closure amount: baseline - closed
        - Same for right eye
        - Asymmetry: abs(left_closure - right_closure) / IOD

        Args:
            baseline_landmarks: (68, 2) resting landmarks
            closure_landmarks: (68, 2) eye-closed landmarks

        Returns:
            dict:
                - asymmetry_ratio: float
                - left_closure_amount: float (IOD-normalized)
                - right_closure_amount: float (IOD-normalized)
                - severity: str
                - affected_side: str
        """
        # Calculate IOD
        iod = self._calculate_iod(baseline_landmarks)
        if iod < 1e-6:
            return self._null_result()

        # Left eye palpebral fissure heights
        left_baseline_height = self._palpebral_fissure_height(baseline_landmarks, 'left')
        left_closed_height = self._palpebral_fissure_height(closure_landmarks, 'left')
        left_closure_amount = (left_baseline_height - left_closed_height) / iod

        # Right eye palpebral fissure heights
        right_baseline_height = self._palpebral_fissure_height(baseline_landmarks, 'right')
        right_closed_height = self._palpebral_fissure_height(closure_landmarks, 'right')
        right_closure_amount = (right_baseline_height - right_closed_height) / iod

        # Asymmetry ratio
        asymmetry_ratio = abs(left_closure_amount - right_closure_amount)

        return {
            'asymmetry_ratio': asymmetry_ratio,
            'left_closure_amount': left_closure_amount,
            'right_closure_amount': right_closure_amount,
            'severity': self.classify_severity(asymmetry_ratio),
            'affected_side': self.determine_affected_side(left_closure_amount, right_closure_amount)
        }

    def compute_frown_asymmetry(self, baseline_landmarks, frown_landmarks):
        """
        Frown asymmetry: eyebrow depression difference.

        Measures:
        - Left brow depression: frown_y - baseline_y (positive = downward)
        - Right brow depression: frown_y - baseline_y
        - Asymmetry: abs(left_depression - right_depression) / IOD

        Args:
            baseline_landmarks: (68, 2) resting landmarks
            frown_landmarks: (68, 2) frowning landmarks

        Returns:
            dict:
                - asymmetry_ratio: float
                - left_depression: float (IOD-normalized)
                - right_depression: float (IOD-normalized)
                - severity: str
                - affected_side: str
        """
        # Calculate IOD
        iod = self._calculate_iod(baseline_landmarks)
        if iod < 1e-6:
            return self._null_result()

        # Brow centers
        left_brow_baseline = baseline_landmarks[self.LEFT_BROW].mean(axis=0)
        left_brow_frown = frown_landmarks[self.LEFT_BROW].mean(axis=0)
        left_depression = (left_brow_frown[1] - left_brow_baseline[1]) / iod

        right_brow_baseline = baseline_landmarks[self.RIGHT_BROW].mean(axis=0)
        right_brow_frown = frown_landmarks[self.RIGHT_BROW].mean(axis=0)
        right_depression = (right_brow_frown[1] - right_brow_baseline[1]) / iod

        # Asymmetry ratio
        asymmetry_ratio = abs(left_depression - right_depression)

        return {
            'asymmetry_ratio': asymmetry_ratio,
            'left_depression': left_depression,
            'right_depression': right_depression,
            'severity': self.classify_severity(asymmetry_ratio),
            'affected_side': self.determine_affected_side(left_depression, right_depression)
        }

    def _null_result(self):
        """Return null result for invalid input."""
        return {
            'asymmetry_ratio': 0.0,
            'left_elevation': 0.0,
            'right_elevation': 0.0,
            'left_closure_amount': 0.0,
            'right_closure_amount': 0.0,
            'left_depression': 0.0,
            'right_depression': 0.0,
            'severity': 'normal',
            'affected_side': 'symmetric'
        }
