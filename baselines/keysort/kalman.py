"""Hierarchical adaptive Kalman filter for KeySORT keypoint tracking."""

from __future__ import annotations

from collections import deque

import numpy as np


class HierarchicalKalmanFilter:
    """Hierarchical adaptive Kalman filter for K-keypoint tracking.

    State vector layout (4K dims): for each keypoint i, block
    [x_i, y_i, vx_i, vy_i]. Central keypoint stores absolute coords;
    all other keypoints store offsets from their parent in the skeleton.

    Measurement vector (2K dims): absolute positions of all keypoints.
    H encodes the hierarchy: for each keypoint, reconstructs absolute
    position by summing offset blocks along the ancestor chain.

    Adaptive noise scaling computes a scalar alpha from the ratio of
    theoretical vs observed innovation covariance traces and applies a
    gamma-based mitigation to prevent noise inflation in consistent frames.

    Args:
        n_keypoints: Number of keypoints K. State dim = 4K.
        central_idx: Index of the root/central keypoint (absolute coords).
        edges: Skeleton edges as (parent_idx, child_idx) pairs.
        base_r: Base measurement noise variance. Defaults to 1.0.
        gamma_window: Number of past innovations used in gamma mitigation.
            Defaults to 5.
    """

    def __init__(
        self,
        n_keypoints: int,
        central_idx: int,
        edges: list[tuple[int, int]],
        base_r: float = 1.0,
        gamma_window: int = 5,
    ) -> None:
        self._n_keypoints = n_keypoints
        self._central_idx = central_idx
        self._edges = edges
        self._base_r = base_r
        self._gamma_window = gamma_window

        # Build parent map: child -> parent (central has no parent -> -1)
        self._parent: dict[int, int] = {}
        for parent_idx, child_idx in edges:
            self._parent[child_idx] = parent_idx

        # State and covariance
        self._mean = np.zeros(4 * n_keypoints)
        self._P = np.zeros((4 * n_keypoints, 4 * n_keypoints))

        # Build constant matrices
        self._F = self._build_F()
        self._H = self._build_H()
        self._R_base = np.diag(np.full(2 * n_keypoints, base_r))

        # Q and P0 depend on R
        sigma_r_sq = base_r
        self._Q = self._build_Q(sigma_r_sq)
        self._P0 = self._Q * 1e10

        # Innovation history for gamma computation: deque of (2K,) vectors
        self._innov_history: deque[np.ndarray] = deque(maxlen=gamma_window)

    def _build_F(self) -> np.ndarray:
        """Build 4K x 4K constant-velocity state transition matrix.

        Returns:
            Transition matrix of shape (4K, 4K).
        """
        K = self._n_keypoints
        dim = 4 * K
        F = np.eye(dim)
        for i in range(K):
            b = 4 * i
            F[b, b + 2] = 1.0  # x += vx
            F[b + 1, b + 3] = 1.0  # y += vy
        return F

    def _build_H(self) -> np.ndarray:
        """Build 2K x 4K observation matrix encoding skeleton hierarchy.

        For the central keypoint, H extracts its position directly.
        For offset keypoints, H sums position blocks along the ancestor
        chain from root to the keypoint.

        Returns:
            Observation matrix of shape (2K, 4K).
        """
        K = self._n_keypoints
        H = np.zeros((2 * K, 4 * K))

        for kp_idx in range(K):
            meas_row_x = 2 * kp_idx
            meas_row_y = 2 * kp_idx + 1

            # Walk from kp_idx up to central; collect all ancestors including self
            chain: list[int] = []
            cur = kp_idx
            while True:
                chain.append(cur)
                if cur == self._central_idx:
                    break
                p = self._parent.get(cur)
                if p is None:
                    # kp_idx is not connected to central — treat as standalone
                    break
                cur = p

            # Sum position state blocks for all nodes in chain
            for node in chain:
                state_col_x = 4 * node
                state_col_y = 4 * node + 1
                H[meas_row_x, state_col_x] = 1.0
                H[meas_row_y, state_col_y] = 1.0

        return H

    def _build_Q(self, sigma_r_sq: float) -> np.ndarray:
        """Build process noise covariance Q.

        Position dims: sigma_r_sq * 1e-5
        Velocity dims: sigma_r_sq * 1e-7

        Args:
            sigma_r_sq: Mean of R diagonal (proxy for sigma_bar^2_R).

        Returns:
            Process noise matrix of shape (4K, 4K).
        """
        K = self._n_keypoints
        q_diag = np.zeros(4 * K)
        pos_noise = sigma_r_sq * 1e-5
        vel_noise = sigma_r_sq * 1e-7
        for i in range(K):
            b = 4 * i
            q_diag[b] = pos_noise  # x
            q_diag[b + 1] = pos_noise  # y
            q_diag[b + 2] = vel_noise  # vx
            q_diag[b + 3] = vel_noise  # vy
        return np.diag(q_diag)

    def initiate(self, measurement: np.ndarray, conf: np.ndarray) -> None:
        """Initialize filter from first absolute keypoint observation.

        Inverts H to get the hierarchical state (offsets) from absolute
        positions, then sets P = P0.

        Args:
            measurement: Absolute keypoint coords flattened, shape (2K,).
            conf: Per-keypoint confidence scores, shape (K,).
        """
        K = self._n_keypoints
        self._mean = np.zeros(4 * K)

        # Solve for position state: positions are offsets in hierarchy.
        # For central: state pos = absolute pos.
        # For each non-central kp: state pos = absolute pos - parent absolute pos.
        abs_pos = measurement.reshape(K, 2)  # (K, 2)

        for kp_idx in range(K):
            if kp_idx == self._central_idx:
                self._mean[4 * kp_idx] = abs_pos[kp_idx, 0]
                self._mean[4 * kp_idx + 1] = abs_pos[kp_idx, 1]
            else:
                parent = self._parent.get(kp_idx)
                if parent is not None:
                    # offset = absolute - parent_absolute
                    self._mean[4 * kp_idx] = abs_pos[kp_idx, 0] - abs_pos[parent, 0]
                    self._mean[4 * kp_idx + 1] = abs_pos[kp_idx, 1] - abs_pos[parent, 1]
                else:
                    # Disconnected: store absolute
                    self._mean[4 * kp_idx] = abs_pos[kp_idx, 0]
                    self._mean[4 * kp_idx + 1] = abs_pos[kp_idx, 1]
            # Velocities remain zero

        # Update R from confidence
        self._R_base = self._build_R(conf)
        sigma_r_sq = float(np.mean(np.diag(self._R_base)))
        self._Q = self._build_Q(sigma_r_sq)
        self._P0 = self._Q * 1e10
        self._P = self._P0.copy()

        # Clear innovation history
        self._innov_history.clear()

    def _build_R(self, conf: np.ndarray) -> np.ndarray:
        """Build diagonal measurement noise matrix scaled by confidence.

        Args:
            conf: Per-keypoint confidence scores, shape (K,).

        Returns:
            Measurement noise matrix of shape (2K, 2K).
        """
        K = self._n_keypoints
        r_diag = np.zeros(2 * K)
        for i in range(K):
            c = max(float(conf[i]), 1e-6)
            noise = self._base_r / c
            r_diag[2 * i] = noise
            r_diag[2 * i + 1] = noise
        return np.diag(r_diag)

    def predict(self) -> None:
        """Predict next state using constant-velocity model.

        Updates mean and covariance:
            mean = F @ mean
            P = F @ P @ F.T + Q
        """
        self._mean = self._F @ self._mean
        self._P = self._F @ self._P @ self._F.T + self._Q
        # Symmetrize
        self._P = (self._P + self._P.T) / 2.0

    def update(
        self,
        measurement: np.ndarray,
        conf: np.ndarray,
        observed_mask: np.ndarray,
    ) -> None:
        """Update state with partial or full keypoint observation.

        Only observed keypoints (where observed_mask is True) contribute
        to the Kalman update. Missing rows are removed from H and R.

        Applies adaptive noise scaling: if observed innovation exceeds
        theoretical, inflates P to increase Kalman gain responsiveness.
        A gamma-based mitigation prevents excessive inflation in stable motion.

        Args:
            measurement: Absolute keypoint coords flattened, shape (2K,).
                Only rows where observed_mask is True are used.
            conf: Per-keypoint confidence scores, shape (K,).
            observed_mask: Boolean mask of shape (K,) indicating which
                keypoints are observed.
        """
        K = self._n_keypoints
        obs_indices = np.where(observed_mask)[0]
        if len(obs_indices) == 0:
            return

        # Build full measurement noise R
        R_full = self._build_R(conf)

        # Select observed rows from H and R
        meas_rows = []
        for ki in obs_indices:
            meas_rows.append(2 * ki)
            meas_rows.append(2 * ki + 1)
        meas_rows_arr = np.array(meas_rows)

        H_obs = self._H[meas_rows_arr, :]  # (2*K_obs, 4K)
        R_obs = R_full[np.ix_(meas_rows_arr, meas_rows_arr)]  # (2*K_obs, 2*K_obs)
        z_obs = measurement[meas_rows_arr]  # (2*K_obs,)

        # Innovation
        y = z_obs - H_obs @ self._mean

        # Theoretical innovation covariance
        S = H_obs @ self._P @ H_obs.T + R_obs

        # Observed innovation covariance (single-sample outer product)
        S_hat = np.outer(y, y)

        # Adaptive alpha
        tr_S = np.trace(S)
        tr_S_hat = np.trace(S_hat)
        alpha = tr_S / tr_S_hat if tr_S_hat >= tr_S and tr_S_hat > 1e-12 else 1.0

        # Gamma mitigation using innovation sign history (Perneel eq. B.29-B.30)
        # gamma_{n,i} = (1/m) * |sum_{j=0}^{m-1} sign(y_{n-j,i})|
        # gamma_n = (1/k) * sum_i gamma_{n,i}
        # Include current innovation in the history for gamma computation
        obs_dim = 2 * len(obs_indices)
        all_innovations = [*list(self._innov_history), y]
        m = len(all_innovations)
        if m > 1 and obs_dim > 0:
            gamma_per_dim = np.zeros(obs_dim)
            for dim_i in range(obs_dim):
                sign_sum = 0.0
                count = 0
                for past_y in all_innovations:
                    if dim_i < len(past_y):
                        sign_sum += np.sign(past_y[dim_i])
                        count += 1
                if count > 0:
                    gamma_per_dim[dim_i] = abs(sign_sum) / count
            gamma = float(np.mean(gamma_per_dim))
            alpha = 1.0 - gamma * (1.0 - alpha)
        alpha = float(np.clip(alpha, 1e-8, 1.0))

        # Store innovation for future gamma computation
        self._innov_history.append(y.copy())

        # Inflate covariance
        P_scaled = self._P / alpha

        # Kalman gain
        S_scaled = H_obs @ P_scaled @ H_obs.T + R_obs
        K_gain = P_scaled @ H_obs.T @ np.linalg.inv(S_scaled)

        # State update
        self._mean = self._mean + K_gain @ y
        eye = np.eye(4 * K)
        self._P = (eye - K_gain @ H_obs) @ P_scaled

        # Symmetrize
        self._P = (self._P + self._P.T) / 2.0

    def get_position(self) -> np.ndarray:
        """Return current estimated absolute keypoint positions.

        Computes H @ mean and reshapes to (K, 2).

        Returns:
            Absolute keypoint positions of shape (K, 2).
        """
        pos_flat = self._H @ self._mean  # (2K,)
        return pos_flat.reshape(self._n_keypoints, 2)

    def get_velocity(self) -> np.ndarray:
        """Return current estimated keypoint velocities.

        For central keypoint, velocities are in absolute coords.
        For offset keypoints, velocities are relative to parent.
        These are returned as stored in the state vector.

        Returns:
            Keypoint velocities of shape (K, 2).
        """
        K = self._n_keypoints
        vels = np.zeros((K, 2))
        for i in range(K):
            b = 4 * i
            vels[i, 0] = self._mean[b + 2]
            vels[i, 1] = self._mean[b + 3]
        return vels
