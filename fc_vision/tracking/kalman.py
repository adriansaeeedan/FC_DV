"""Kalman filter tracker for bounding boxes (SORT-style)."""

from __future__ import annotations

import numpy as np


def _box_xyxy_to_z(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to state observation [cx, cy, s, r].

    s = area, r = aspect ratio (w/h).
    """
    w = box[2] - box[0]
    h = box[3] - box[1]
    cx = box[0] + w / 2.0
    cy = box[1] + h / 2.0
    s = w * h
    r = w / float(h) if h > 0 else 1.0
    return np.array([cx, cy, s, r], dtype=np.float64).reshape(4, 1)


def _z_to_box_xyxy(z: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, s, r, ...] back to [x1, y1, x2, y2]."""
    z_flat = z.flatten()
    cx, cy, s, r = float(z_flat[0]), float(z_flat[1]), float(z_flat[2]), float(z_flat[3])
    s = max(s, 1e-6)
    r = max(r, 1e-6)
    w = np.sqrt(s * r)
    h = s / w if w > 0 else 1.0
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


class KalmanBoxTracker:
    """Single-object Kalman filter tracker operating on bounding boxes.

    State vector (7-dim): [cx, cy, s, r, v_cx, v_cy, v_s]
    Observation (4-dim):  [cx, cy, s, r]

    Constant-velocity model: position = prev_position + velocity.
    """

    _id_counter: int = 0

    def __init__(self, box: np.ndarray) -> None:
        """Initialise with first detection [x1, y1, x2, y2]."""
        KalmanBoxTracker._id_counter += 1
        self.id = KalmanBoxTracker._id_counter

        # --- State transition matrix F (7x7) --
        # State: [cx, cy, s, r, v_cx, v_cy, v_s]
        # Transitions: cx+=v_cx (0→4), cy+=v_cy (1→5), s+=v_s (2→6); r has no vel
        self.F = np.eye(7, dtype=np.float64)
        for i in range(3):
            self.F[i, i + 4] = 1.0   # pos += vel (indices 0,1,2 → 4,5,6)

        # --- Observation matrix H (4x7) ---
        self.H = np.zeros((4, 7), dtype=np.float64)
        np.fill_diagonal(self.H, 1.0)

        # --- Process noise Q ---
        self.Q = np.eye(7, dtype=np.float64)
        self.Q[4:, 4:] *= 0.01

        # --- Observation noise R ---
        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        # --- Initial covariance P ---
        self.P = np.eye(7, dtype=np.float64)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

        # --- State x ---
        z = _box_xyxy_to_z(box)
        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = z

        self.time_since_update: int = 0
        self.hit_streak: int = 0
        self.age: int = 0

    # ------------------------------------------------------------------

    def predict(self) -> np.ndarray:
        """Advance state by one time step and return predicted box [x1,y1,x2,y2]."""
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0.0

        # Predict: x = F*x
        self.x = self.F @ self.x
        # Covariance: P = F*P*F' + Q
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        return _z_to_box_xyxy(self.x)

    def update(self, box: np.ndarray) -> None:
        """Update the tracker with a new matched detection."""
        self.time_since_update = 0
        self.hit_streak += 1

        z = _box_xyxy_to_z(box)
        y = z - self.H @ self.x                              # innovation
        S = self.H @ self.P @ self.H.T + self.R              # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)             # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def get_state(self) -> np.ndarray:
        """Return current estimated bounding box [x1, y1, x2, y2]."""
        return _z_to_box_xyxy(self.x)

    @classmethod
    def reset_id_counter(cls) -> None:
        cls._id_counter = 0
