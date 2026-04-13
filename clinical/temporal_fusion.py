"""Temporal LSTM smoothing utilities.

Phase 05 is treated as an optional UI/display smoother on top of the raw
detector output. It must not be described as a landmark-accuracy improvement.

Supported checkpoint formats:
- Legacy pure `state_dict` files.
- Deploy bundles containing `model_state_dict` plus `deploy_config`.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn


def _extract_state_dict_and_config(checkpoint: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        config = checkpoint.get("deploy_config") or checkpoint.get("config") or {}
        return checkpoint["model_state_dict"], dict(config)
    if isinstance(checkpoint, dict):
        return checkpoint, {}
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")


def _infer_num_layers(state_dict: dict[str, torch.Tensor]) -> int:
    pattern = re.compile(r"^lstm\.weight_ih_l(\d+)")
    layers = {
        int(match.group(1))
        for key in state_dict
        if (match := pattern.match(key))
    }
    return max(layers) + 1 if layers else 2


def _infer_spec(state_dict: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, Any]:
    weight_ih = state_dict.get("lstm.weight_ih_l0")
    if weight_ih is None:
        raise KeyError("Missing `lstm.weight_ih_l0` in temporal checkpoint")

    hidden_dim = int(weight_ih.shape[0] // 4)
    input_dim = int(weight_ih.shape[1])
    num_layers = int(config.get("num_layers", _infer_num_layers(state_dict)))
    dropout = float(config.get("dropout", 0.2))
    output_mode = str(config.get("output_mode", "direct_linear" if "fc.weight" in state_dict else "direct_mlp"))
    delta_limit = float(config.get("delta_limit", 0.08))
    lookahead_frames = int(config.get("lookahead_frames", 0))
    target_frame_index = config.get("target_frame_index")

    return {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "output_mode": output_mode,
        "delta_limit": delta_limit,
        "lookahead_frames": lookahead_frames,
        "target_frame_index": target_frame_index,
    }


def _normalize_target_index(target_index: Any, seq_len: int) -> int:
    if isinstance(target_index, torch.Tensor):
        flat = target_index.reshape(-1)
        target_index = int(flat[0].item())
        if flat.numel() > 1 and not torch.all(flat == flat[0]):
            raise ValueError("Batch target indices must be identical")
    if target_index is None:
        return seq_len - 1

    index = int(target_index)
    if index < 0:
        index += seq_len
    if index < 0 or index >= seq_len:
        raise ValueError(f"Invalid target index {index} for sequence length {seq_len}")
    return index


class TemporalFusionLSTM(nn.Module):
    """Bidirectional LSTM for temporal landmark smoothing."""

    def __init__(
        self,
        input_dim: int = 204,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_mode: str = "direct_mlp",
        delta_limit: float = 0.08,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.output_mode = output_mode
        self.delta_limit = float(delta_limit)

        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )

        if self.output_mode == "direct_linear":
            self.fc = nn.Linear(self.hidden_dim * 2, 68 * 2)
            self.head = None
        else:
            self.fc = None
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.hidden_dim, 68 * 2),
            )

    def _project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.fc is not None:
            projected = self.fc(hidden)
        else:
            original_shape = hidden.shape[:-1]
            projected = self.head(hidden.reshape(-1, hidden.shape[-1]))
            projected = projected.view(*original_shape, 68 * 2)
        return projected

    def forward(
        self,
        landmark_sequence: torch.Tensor,
        return_sequence: bool = False,
        target_index: Any = None,
    ) -> torch.Tensor:
        batch_size, seq_len, num_kpts, feat_dim = landmark_sequence.shape
        if num_kpts * feat_dim != self.input_dim:
            raise ValueError(
                f"Input feature mismatch: got {num_kpts * feat_dim}, expected {self.input_dim}"
            )

        x = landmark_sequence.reshape(batch_size, seq_len, self.input_dim)
        lstm_out, _ = self.lstm(x)
        if return_sequence:
            pred = self._project_hidden(lstm_out).view(batch_size, seq_len, num_kpts, 2)
        else:
            resolved_index = _normalize_target_index(target_index, seq_len)
            target_hidden = lstm_out[:, resolved_index, :]
            pred = self._project_hidden(target_hidden).view(batch_size, num_kpts, 2)
        if self.output_mode == "residual":
            if return_sequence:
                raw_xy = landmark_sequence[:, :, :, :2]
            else:
                raw_xy = landmark_sequence[:, resolved_index, :, :2]
            pred = raw_xy + torch.tanh(pred) * self.delta_limit

        return pred.clamp(0.0, 1.0)


class TemporalSmoother:
    """Frame-by-frame temporal smoother with checkpoint auto-detection."""

    def __init__(
        self,
        checkpoint_path: str,
        window_size: int = 16,
        min_warmup: int = 8,
        device: str = "cuda",
    ) -> None:
        device_name = device.lower()
        self.device = "cuda" if device_name in {"cuda", "gpu"} and torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict, config = _extract_state_dict_and_config(checkpoint)
        spec = _infer_spec(state_dict, config)

        self.window_size = int(config.get("window_size", window_size))
        self.min_warmup = int(config.get("min_warmup", min_warmup))
        self.lookahead_frames = int(spec.get("lookahead_frames", 0))
        default_target_index = self.window_size - 1 - self.lookahead_frames
        self.target_frame_index = int(
            spec["target_frame_index"]
            if spec.get("target_frame_index") is not None
            else config.get("target_frame_index", default_target_index)
        )
        if self.target_frame_index < 0 or self.target_frame_index >= self.window_size:
            raise ValueError(
                f"Invalid target_frame_index={self.target_frame_index} for window_size={self.window_size}"
            )
        self.expected_input_dim = int(spec["input_dim"])
        self.history: deque[np.ndarray] = deque(maxlen=self.window_size)
        self.required_history = max(self.min_warmup, self.lookahead_frames + 1)
        self._warmed_up = False

        self.model = TemporalFusionLSTM(
            input_dim=spec["input_dim"],
            hidden_dim=spec["hidden_dim"],
            num_layers=spec["num_layers"],
            dropout=spec["dropout"],
            output_mode=spec["output_mode"],
            delta_limit=spec["delta_limit"],
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def reset(self) -> None:
        self.history.clear()
        self._warmed_up = False

    def _build_features(self, landmarks: np.ndarray, confidences: Optional[np.ndarray]) -> np.ndarray:
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.ndim != 2 or landmarks.shape[1] != 2:
            raise ValueError(f"Expected landmarks with shape (68, 2), got {landmarks.shape}")

        if self.expected_input_dim == landmarks.shape[0] * 2:
            return landmarks

        if self.expected_input_dim == landmarks.shape[0] * 3:
            if confidences is None:
                conf = np.ones((landmarks.shape[0], 1), dtype=np.float32)
            else:
                conf = np.asarray(confidences, dtype=np.float32).reshape(-1, 1)
            return np.concatenate([landmarks, conf], axis=1)

        raise ValueError(
            f"Unsupported checkpoint input dim {self.expected_input_dim} for {landmarks.shape[0]} landmarks"
        )

    def smooth(self, landmarks: np.ndarray, confidences: Optional[np.ndarray] = None) -> np.ndarray:
        features = self._build_features(landmarks, confidences)
        self.history.append(features.copy())

        if len(self.history) < self.required_history:
            return np.asarray(landmarks, dtype=np.float32)

        seq = list(self.history)
        if len(seq) < self.window_size:
            seq = [seq[0]] * (self.window_size - len(seq)) + seq

        seq_tensor = torch.tensor(np.asarray(seq), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            smoothed = self.model(seq_tensor, target_index=self.target_frame_index)[0].cpu().numpy()

        self._warmed_up = True
        return np.clip(smoothed, 0.0, 1.0)

    @property
    def is_warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def buffer_fill(self) -> float:
        return min(1.0, len(self.history) / max(self.required_history, 1))

    @property
    def output_delay_frames(self) -> int:
        return self.lookahead_frames

    @property
    def uses_future_context(self) -> bool:
        return self.lookahead_frames > 0


def create_smoother(checkpoint_path: str, device: str = "auto") -> TemporalSmoother:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return TemporalSmoother(checkpoint_path=checkpoint_path, device=device)


LSTMSmoother = TemporalSmoother
