"""Constant-velocity Kalman filter for arbitrary-K keypoint tracking."""

from typing import Any

import numpy as np


class KeypointKalmanFilter:
    """Kalman filter with 4K-dimensional state for K keypoints.

    State vector layout: [x1, y1, vx1, vy1, x2, y2, vx2, vy2, ...]
    Each keypoint gets a 4-element block: (x, y, vx, vy).

    Measurement vector: [x1, y1, x2, y2, ...] (2K-dimensional, positions only).

    Args:
        n_keypoints: Number of keypoints (K). State dimension is 4K.
        base_r: Base measurement noise value. Actual noise per keypoint
            dimension is base_r / confidence. Defaults to 1.0.
        process_noise_position: Process noise for position components of Q.
            Defaults to 1.0.
        process_noise_velocity: Process noise for velocity components of Q.
            Defaults to 0.01.
    """

    def __init__(
        self,
        n_keypoints: int,
        base_r: float = 10.0,
        process_noise_position: float = 1.0,
        process_noise_velocity: float = 0.01,
    ) -> None:
        self._n_keypoints = n_keypoints
        self._base_r = base_r
        self._dim_state = 4 * n_keypoints
        self._dim_meas = 2 * n_keypoints

        # State transition matrix F (constant velocity, dt=1)
        self._F = self._build_transition_matrix(n_keypoints)

        # Measurement matrix H (extracts positions from state)
        self._H = self._build_measurement_matrix(n_keypoints)

        # Process noise Q
        self._Q = self._build_process_noise(
            n_keypoints, process_noise_position, process_noise_velocity
        )

        # Initial state
        self._mean = np.zeros(self._dim_state)
        self._covariance = np.eye(self._dim_state) * 10.0

    @staticmethod
    def _build_transition_matrix(n_keypoints: int) -> np.ndarray:
        """Build state transition matrix F for constant-velocity model.

        Args:
            n_keypoints: Number of keypoints.

        Returns:
            Transition matrix of shape (4K, 4K).
        """
        dim = 4 * n_keypoints
        F = np.eye(dim)
        for i in range(n_keypoints):
            base = 4 * i
            F[base, base + 2] = 1.0  # x += vx * dt (dt=1)
            F[base + 1, base + 3] = 1.0  # y += vy * dt
        return F

    @staticmethod
    def _build_measurement_matrix(n_keypoints: int) -> np.ndarray:
        """Build measurement matrix H that extracts positions from state.

        Args:
            n_keypoints: Number of keypoints.

        Returns:
            Measurement matrix of shape (2K, 4K).
        """
        dim_state = 4 * n_keypoints
        dim_meas = 2 * n_keypoints
        H = np.zeros((dim_meas, dim_state))
        for i in range(n_keypoints):
            H[2 * i, 4 * i] = 1.0  # x
            H[2 * i + 1, 4 * i + 1] = 1.0  # y
        return H

    @staticmethod
    def _build_process_noise(
        n_keypoints: int,
        position_noise: float,
        velocity_noise: float,
    ) -> np.ndarray:
        """Build process noise covariance matrix Q.

        Args:
            n_keypoints: Number of keypoints.
            position_noise: Noise variance for position components.
            velocity_noise: Noise variance for velocity components.

        Returns:
            Process noise matrix of shape (4K, 4K).
        """
        dim = 4 * n_keypoints
        Q = np.zeros((dim, dim))
        for i in range(n_keypoints):
            base = 4 * i
            Q[base, base] = position_noise  # x
            Q[base + 1, base + 1] = position_noise  # y
            Q[base + 2, base + 2] = velocity_noise  # vx
            Q[base + 3, base + 3] = velocity_noise  # vy
        return Q

    def initiate(self, keypoints: np.ndarray, keypoint_conf: np.ndarray) -> None:
        """Initialize filter state from first observation.

        Sets positions to measured values and velocities to zero.
        Initial covariance is large for velocities (unknown) and
        smaller for positions (observed).

        Args:
            keypoints: Observed keypoint positions of shape (K, 2).
            keypoint_conf: Per-keypoint confidence of shape (K,).
        """
        self._mean = np.zeros(self._dim_state)
        for i in range(self._n_keypoints):
            base = 4 * i
            self._mean[base] = keypoints[i, 0]  # x
            self._mean[base + 1] = keypoints[i, 1]  # y
            # velocities remain zero

        # Initial covariance: match AquaPose source — 10.0 for positions,
        # 1000.0 for velocities (high uncertainty in initial velocity)
        self._covariance = np.zeros((self._dim_state, self._dim_state))
        for i in range(self._n_keypoints):
            base = 4 * i
            self._covariance[base, base] = 10.0  # position x
            self._covariance[base + 1, base + 1] = 10.0  # position y
            self._covariance[base + 2, base + 2] = 1000.0  # velocity x
            self._covariance[base + 3, base + 3] = 1000.0  # velocity y

    def predict(self) -> None:
        """Predict next state using constant-velocity model.

        Updates mean and covariance according to:
            mean = F @ mean
            covariance = F @ P @ F.T + Q
        """
        self._mean = self._F @ self._mean
        self._covariance = self._F @ self._covariance @ self._F.T + self._Q
        # Symmetrize to prevent numerical drift
        self._covariance = (self._covariance + self._covariance.T) / 2

    def update(self, keypoints: np.ndarray, keypoint_conf: np.ndarray) -> None:
        """Incorporate a measurement into the state estimate.

        Measurement noise R is scaled inversely by per-keypoint confidence:
        R_ii = base_r / max(conf_k, 1e-4) for each keypoint dimension pair.

        Args:
            keypoints: Observed keypoint positions of shape (K, 2).
            keypoint_conf: Per-keypoint confidence of shape (K,).
        """
        # Build measurement noise R
        R = np.zeros((self._dim_meas, self._dim_meas))
        for i in range(self._n_keypoints):
            conf = max(keypoint_conf[i], 1e-6)
            noise = self._base_r / conf
            R[2 * i, 2 * i] = noise  # x noise
            R[2 * i + 1, 2 * i + 1] = noise  # y noise

        # Measurement vector
        z = keypoints.flatten()  # (2K,)

        # Innovation
        y = z - self._H @ self._mean

        # Innovation covariance
        S = self._H @ self._covariance @ self._H.T + R

        # Kalman gain
        K = self._covariance @ self._H.T @ np.linalg.inv(S)

        # State update
        self._mean = self._mean + K @ y
        identity = np.eye(self._dim_state)
        self._covariance = (identity - K @ self._H) @ self._covariance

        # Symmetrize to prevent numerical drift
        self._covariance = (self._covariance + self._covariance.T) / 2

    @property
    def predicted_keypoints(self) -> np.ndarray:
        """Extract predicted keypoint positions from state.

        Returns:
            Keypoint positions of shape (K, 2).
        """
        positions = np.zeros((self._n_keypoints, 2))
        for i in range(self._n_keypoints):
            base = 4 * i
            positions[i, 0] = self._mean[base]
            positions[i, 1] = self._mean[base + 1]
        return positions

    @property
    def predicted_velocities(self) -> np.ndarray:
        """Extract predicted keypoint velocities from state.

        Returns:
            Keypoint velocities of shape (K, 2).
        """
        velocities = np.zeros((self._n_keypoints, 2))
        for i in range(self._n_keypoints):
            base = 4 * i
            velocities[i, 0] = self._mean[base + 2]
            velocities[i, 1] = self._mean[base + 3]
        return velocities

    def get_state(self) -> dict[str, Any]:
        """Serialize filter state to a plain dictionary.

        Returns:
            Dictionary with keys 'mean' (ndarray), 'covariance' (ndarray),
            and 'n_keypoints' (int). Arrays are copies.
        """
        return {
            "mean": self._mean.copy(),
            "covariance": self._covariance.copy(),
            "n_keypoints": self._n_keypoints,
        }

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        base_r: float = 10.0,
        process_noise_position: float = 1.0,
        process_noise_velocity: float = 0.01,
    ) -> "KeypointKalmanFilter":
        """Create a filter instance from a serialized state dictionary.

        Args:
            state: Dictionary from get_state() with 'mean', 'covariance',
                and 'n_keypoints'.
            base_r: Base measurement noise value.
            process_noise_position: Process noise for position components.
            process_noise_velocity: Process noise for velocity components.

        Returns:
            New KeypointKalmanFilter with restored state.
        """
        kf = cls(
            n_keypoints=state["n_keypoints"],
            base_r=base_r,
            process_noise_position=process_noise_position,
            process_noise_velocity=process_noise_velocity,
        )
        kf._mean = state["mean"].copy()
        kf._covariance = state["covariance"].copy()
        return kf
