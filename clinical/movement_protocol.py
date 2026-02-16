"""
Guided facial movement protocol for stroke/CN VII palsy screening.

Manages state machine for voluntary movement detection (smile, eye closure, frown)
with auto-progression, baseline capture, and movement validation.

States: IDLE → RESTING → SMILE → EYE_CLOSURE → FROWN → COMPLETE
"""

import numpy as np
import time
from enum import Enum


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
            State.RESTING: "Please relax your face",
            State.TRANSITION: "Get ready...",
            State.SMILE: "Please smile!",
            State.EYE_CLOSURE: "Close your eyes!",
            State.FROWN: "Please frown!",
            State.COMPLETE: "Assessment complete"
        }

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

    def update(self, current_time, landmarks):
        """
        Update state machine based on elapsed time.

        Args:
            current_time: float, current timestamp (seconds)
            landmarks: (68, 2) array, current frame landmarks (normalized coords)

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
            if landmarks is not None:
                self._capture_baseline_frame(landmarks)

            if elapsed >= self.hold_duration:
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

        # Calculate IOD for normalization
        iod = np.linalg.norm(baseline_landmarks[36] - baseline_landmarks[45])
        if iod < 1e-6:
            return False

        if state == State.SMILE:
            return self._validate_smile(current_landmarks, baseline_landmarks, iod)
        elif state == State.EYE_CLOSURE:
            return self._validate_eye_closure(current_landmarks, baseline_landmarks, iod)
        elif state == State.FROWN:
            return self._validate_frown(current_landmarks, baseline_landmarks, iod)

        return False

    def _validate_smile(self, current, baseline, iod):
        """Validate smile: mouth corners move up."""
        # Left corner (48), right corner (54)
        left_change = (baseline[48][1] - current[48][1]) / iod
        right_change = (baseline[54][1] - current[54][1]) / iod

        # At least one corner moves up >5% IOD
        return (left_change > 0.05) or (right_change > 0.05)

    def _validate_eye_closure(self, current, baseline, iod):
        """Validate eye closure: palpebral fissure reduces."""
        def fissure_height(landmarks, eye='left'):
            if eye == 'left':
                upper = landmarks[[37, 38]].mean(axis=0)
                lower = landmarks[[41, 40]].mean(axis=0)
            else:
                upper = landmarks[[43, 44]].mean(axis=0)
                lower = landmarks[[47, 46]].mean(axis=0)
            return abs(upper[1] - lower[1])

        # Baseline fissure heights
        left_base = fissure_height(baseline, 'left')
        right_base = fissure_height(baseline, 'right')

        # Current fissure heights
        left_curr = fissure_height(current, 'left')
        right_curr = fissure_height(current, 'right')

        # Closure amounts
        left_closure = (left_base - left_curr) / iod
        right_closure = (right_base - right_curr) / iod

        # At least one eye closes >15% IOD
        return (left_closure > 0.15) or (right_closure > 0.15)

    def _validate_frown(self, current, baseline, iod):
        """Validate frown: eyebrows move down."""
        # Brow centers
        left_brow_base = baseline[17:22].mean(axis=0)
        right_brow_base = baseline[22:27].mean(axis=0)

        left_brow_curr = current[17:22].mean(axis=0)
        right_brow_curr = current[22:27].mean(axis=0)

        # Depression (positive = downward)
        left_depression = (left_brow_curr[1] - left_brow_base[1]) / iod
        right_depression = (right_brow_curr[1] - right_brow_base[1]) / iod

        # At least one brow moves down >5% IOD
        return (left_depression > 0.05) or (right_depression > 0.05)
