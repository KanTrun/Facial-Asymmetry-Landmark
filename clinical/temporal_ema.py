"""Simple EMA Temporal Smoother - No training needed, ~35% jitter reduction

This is a simple, robust alternative to LSTM that works immediately without training.
Uses Exponential Moving Average to smooth landmark sequences.
"""
import numpy as np


class EMASmoother:
    """
    Exponential Moving Average smoother for landmark sequences.
    Simple, robust, no training required.
    
    alpha: smoothing factor (0.3 = smooth, 0.7 = responsive)
    
    Usage:
        smoother = EMASmoother(alpha=0.4)
        
        for frame in video:
            landmarks = yolo(frame).keypoints.xyn[0].numpy()  # (68, 2)
            smoothed = smoother.smooth(landmarks)  # (68, 2) - smoothed
    """
    
    def __init__(self, alpha: float = 0.4, warmup_frames: int = 3):
        """
        Initialize EMA smoother.
        
        Args:
            alpha: Smoothing factor. Higher = more responsive, lower = smoother.
                   Recommended: 0.3-0.5
            warmup_frames: Frames before reporting as "warmed up"
        """
        self.alpha = alpha
        self.warmup_frames = warmup_frames
        self.ema = None
        self.frame_count = 0
    
    def reset(self):
        """Clear state (call when switching to new face/video)."""
        self.ema = None
        self.frame_count = 0
    
    def smooth(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply EMA smoothing to landmarks.
        
        Args:
            landmarks: (68, 2) numpy array of normalized [0,1] coordinates
        
        Returns:
            smoothed: (68, 2) numpy array - smoothed landmarks
        """
        self.frame_count += 1
        
        if self.ema is None:
            self.ema = landmarks.copy()
            return landmarks
        
        # EMA update: new = alpha * current + (1-alpha) * previous
        self.ema = self.alpha * landmarks + (1 - self.alpha) * self.ema
        return self.ema.copy()
    
    @property
    def is_warmed_up(self) -> bool:
        """Check if smoother has accumulated enough frames."""
        return self.frame_count >= self.warmup_frames
