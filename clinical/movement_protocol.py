"""
Guided facial movement protocol for stroke/CN VII palsy screening.

Manages state machine for voluntary movement detection (smile, eye closure, frown)
with auto-progression, baseline capture, and movement validation.

States: IDLE → RESTING → SMILE → EYE_CLOSURE → FROWN → COMPLETE
"""

import numpy as np
import time
from enum import Enum

from clinical.voluntary_movement_metrics import VoluntaryMovementAnalyzer


class State(Enum):
    """Protocol states."""
    IDLE = "idle"
    RESTING = "resting"
    TRANSITION = "transition"
    SMILE = "smile"
    EYE_CLOSURE = "eye_closure"
    FROWN = "frown"
    COMPLETE = "complete"


class MovementProtocol:
    """
    Guided facial movement protocol controller.

    Features:
    - Auto-progression through movement sequence
    - Baseline capture during resting state
    - Movement validation
    - Progress tracking
    """

    def __init__(self, hold_duration=3.0, transition_duration=2.0):
        """
        Initialize protocol controller.

        Args:
            hold_duration: Seconds to hold each movement (default: 3.0)
            transition_duration: Seconds between movements (default: 2.0)
        """
        self.hold_duration = hold_duration
        self.transition_duration = transition_duration

        # State management
        self.current_state = State.IDLE
        self.state_start_time = None
        self.next_state = None

        # Baseline capture
        self.baseline_landmarks = None
        self.baseline_frames = []

        # Movement sequence
        self.movement_sequence = [
            State.RESTING,
            State.SMILE,
            State.EYE_CLOSURE,
            State.FROWN
        ]
        self.current_movement_index = 0

        # Prompts for each state
        self.prompts = {
            State.IDLE: "Click 'Start Assessment' to begin",
            State.RESTING: "Please relax your face and look straight ahead",
            State.TRANSITION: "Get ready...",
            State.SMILE: "Please smile!",
            State.EYE_CLOSURE: "Close your eyes!",
            State.FROWN: "Please frown!",
            State.COMPLETE: "Assessment complete"
        }
        self.movement_analyzer = VoluntaryMovementAnalyzer()

    def start(self):
        """Start protocol from IDLE state."""
        self.current_state = State.RESTING
        self.state_start_time = time.time()
        self.current_movement_index = 0
        self.baseline_landmarks = None
        self.baseline_frames = []

    def reset(self):
        """Reset protocol to IDLE state."""
        self.current_state = State.IDLE
        self.state_start_time = None
        self.current_movement_index = 0
        self.baseline_landmarks = None
        self.baseline_frames = []

    def update(self, current_time, landmarks, baseline_ready=True, capture_baseline=True):
        """
        Update state machine based on elapsed time.

        Args:
            current_time: float, current timestamp (seconds)
            landmarks: (68, 2) array, current frame landmarks (normalized coords)
            baseline_ready: bool, whether the neutral baseline is stable enough
            capture_baseline: bool, whether the current frame qualifies for baseline capture

        Returns:
            dict with keys:
                - state: current state name (str)
                - prompt: instruction text for user (str)
                - progress: float 0-1, completion percentage
                - baseline_captured: bool
                - movement_detected: bool (for current movement)
        """
        if self.current_state == State.IDLE:
            return {
                'state': 'idle',
                'prompt': self.prompts[State.IDLE],
                'progress': 0.0,
                'baseline_captured': False,
                'movement_detected': False
            }

        # Calculate elapsed time in current state
        elapsed = current_time - self.state_start_time

        # Handle state transitions
        if self.current_state == State.RESTING:
            # Capture baseline
            if landmarks is not None and capture_baseline:
                self._capture_baseline_frame(landmarks)

            if elapsed >= self.hold_duration and baseline_ready:
                # Finalize baseline and transition
                self._finalize_baseline()
                self._transition_to_next_movement()

        elif self.current_state == State.TRANSITION:
            if elapsed >= self.transition_duration:
                # Move to next movement state
                self._advance_to_movement()

        elif self.current_state in [State.SMILE, State.EYE_CLOSURE, State.FROWN]:
            if elapsed >= self.hold_duration:
                # Check if more movements or complete
                if self.current_movement_index < len(self.movement_sequence) - 1:
                    self._transition_to_next_movement()
                else:
                    self.current_state = State.COMPLETE
                    self.state_start_time = current_time

        # Calculate progress
        progress = self._calculate_progress()

        # Validate movement
        movement_detected = False
        if self.current_state in [State.SMILE, State.EYE_CLOSURE, State.FROWN]:
            if landmarks is not None and self.baseline_landmarks is not None:
                movement_detected = self.validate_movement(
                    self.current_state, landmarks, self.baseline_landmarks)

        return {
            'state': self.current_state.value,
            'prompt': self._get_current_prompt(),
            'progress': progress,
            'baseline_captured': self.baseline_landmarks is not None,
            'movement_detected': movement_detected
        }

    def get_baseline_landmarks(self):
        """Return captured baseline landmarks from RESTING state."""
        return self.baseline_landmarks

    def _capture_baseline_frame(self, landmarks):
        """Add frame to baseline averaging window."""
        self.baseline_frames.append(landmarks.copy())
        # Keep last 30 frames (~1 second at 30 FPS)
        if len(self.baseline_frames) > 30:
            self.baseline_frames.pop(0)

    def _finalize_baseline(self):
        """Average baseline frames for stable reference."""
        if len(self.baseline_frames) > 0:
            self.baseline_landmarks = np.mean(self.baseline_frames, axis=0)

    def _transition_to_next_movement(self):
        """Transition to TRANSITION state before next movement."""
        self.current_state = State.TRANSITION
        self.state_start_time = time.time()
        self.current_movement_index += 1

    def _advance_to_movement(self):
        """Advance from TRANSITION to actual movement state."""
        if self.current_movement_index < len(self.movement_sequence):
            self.current_state = self.movement_sequence[self.current_movement_index]
            self.state_start_time = time.time()

    def _calculate_progress(self):
        """Calculate completion percentage (0-1)."""
        if self.current_state == State.IDLE:
            return 0.0
        elif self.current_state == State.COMPLETE:
            return 1.0

        # Total segments: RESTING + 3×(TRANSITION + MOVEMENT)
        # RESTING: 0-20%, SMILE: 20-40%, EYE_CLOSURE: 40-70%, FROWN: 70-100%
        segment_progress = {
            State.RESTING: (0.0, 0.2),
            State.SMILE: (0.2, 0.45),
            State.EYE_CLOSURE: (0.45, 0.72),
            State.FROWN: (0.72, 1.0)
        }

        if self.current_state in segment_progress:
            start, end = segment_progress[self.current_state]
            elapsed = time.time() - self.state_start_time
            segment_percent = min(1.0, elapsed / self.hold_duration)
            return start + (end - start) * segment_percent
        elif self.current_state == State.TRANSITION:
            # Use progress of previous movement
            if self.current_movement_index > 0:
                prev_state = self.movement_sequence[self.current_movement_index - 1]
                if prev_state in segment_progress:
                    return segment_progress[prev_state][1]

        return 0.5  # Default midpoint

    def _get_current_prompt(self):
        """Get prompt text for current state."""
        if self.current_state == State.TRANSITION:
            # Next movement prompt
            if self.current_movement_index < len(self.movement_sequence):
                next_state = self.movement_sequence[self.current_movement_index]
                return f"Get ready: {self.prompts.get(next_state, 'Next movement')}"

        return self.prompts.get(self.current_state, "")

    def validate_movement(self, state, current_landmarks, baseline_landmarks):
        """
        Detect if user actually performed requested movement.

        Args:
            state: current movement state
            current_landmarks: (68, 2) current landmarks
            baseline_landmarks: (68, 2) resting landmarks

        Returns:
            bool: True if movement detected with sufficient magnitude
        """
        if current_landmarks is None or baseline_landmarks is None:
            return False

        if state == State.SMILE:
            return self._validate_smile(current_landmarks, baseline_landmarks)
        elif state == State.EYE_CLOSURE:
            return self._validate_eye_closure(current_landmarks, baseline_landmarks)
        elif state == State.FROWN:
            return self._validate_frown(current_landmarks, baseline_landmarks)

        return False

    def _validate_smile(self, current, baseline):
        """Validate smile / unilateral mouth pull with pose-aligned corner activation."""
        metrics = self.movement_analyzer.compute_smile_asymmetry(baseline, current)
        threshold = 0.04 + (0.03 * metrics.get("pose_context", 0.0))
        return max(metrics["left_activation"], metrics["right_activation"]) > threshold

    def _validate_eye_closure(self, current, baseline):
        """Validate eye closure with aspect-ratio reduction, not raw screen y."""
        metrics = self.movement_analyzer.compute_eye_closure_asymmetry(baseline, current)
        threshold = 0.08 + (0.04 * metrics.get("pose_context", 0.0))
        return max(metrics["left_closure_amount"], metrics["right_closure_amount"]) > threshold

    def _validate_frown(self, current, baseline):
        """Validate frown with brow-eye gap reduction in the baseline face frame."""
        metrics = self.movement_analyzer.compute_frown_asymmetry(baseline, current)
        threshold = 0.035 + (0.03 * metrics.get("pose_context", 0.0))
        return max(metrics["left_depression"], metrics["right_depression"]) > threshold
