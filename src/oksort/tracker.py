"""Tracker engine: internal track state machine and public KeypointTracker API."""

from __future__ import annotations

from collections import deque

import numpy as np

from .cost import oks_cost_matrix
from .kalman import KeypointKalmanFilter
from .types import TrackState


class _Track:
    """Per-track mutable state container with ORU/OCR recovery.

    Wraps a ``KeypointKalmanFilter`` with lifecycle management, ORU
    (observation-centric re-update for occlusion recovery), and OCR
    (observation-centric recovery from observation history).

    Args:
        track_id: Unique integer identifier for this track.
        n_keypoints: Number of keypoints (K).
        initial_keypoints: First observed keypoints, shape (K, 2).
        initial_keypoint_conf: First observed confidences, shape (K,).
        n_init: Consecutive hits required for TENTATIVE -> CONFIRMED.
        base_r: Base measurement noise for the Kalman filter.
    """

    def __init__(
        self,
        track_id: int,
        n_keypoints: int,
        initial_keypoints: np.ndarray,
        initial_keypoint_conf: np.ndarray,
        n_init: int = 3,
        base_r: float = 1.0,
    ) -> None:
        self.track_id = track_id
        self.n_keypoints = n_keypoints
        self.n_init = n_init
        self._base_r = base_r

        # Create and initialize Kalman filter
        self.kf = KeypointKalmanFilter(n_keypoints=n_keypoints, base_r=base_r)
        self.kf.initiate(initial_keypoints, initial_keypoint_conf)

        # Lifecycle state
        self.state = TrackState.TENTATIVE
        self.time_since_update: int = 0
        self.hit_streak: int = 1  # Initial detection counts
        self.detected_count: int = 1

        # OCR: ring buffer of (keypoints, keypoint_conf) from detected frames
        self.obs_history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=5)
        self.obs_history.append(
            (initial_keypoints.copy(), initial_keypoint_conf.copy())
        )

        # ORU: pre-coast state snapshot
        self._pre_coast_state: dict | None = None

        # Merger state
        self.merger_partner_id: int | None = None
        self.merger_frames: int = 0

    def mark_missed(self) -> None:
        """Record a missed frame (no detection match).

        Saves pre-coast KF state on the first miss for ORU recovery.
        Subsequent misses do not overwrite the saved state.
        """
        if self.time_since_update == 0:
            self._pre_coast_state = self.kf.get_state()
        self.time_since_update += 1
        self.hit_streak = 0

    def match_update(self, keypoints: np.ndarray, keypoint_conf: np.ndarray) -> None:
        """Update track with a matched detection.

        If recovering from coasting, applies ORU: restores pre-coast KF
        state and runs update from that baseline.

        Args:
            keypoints: Observed keypoint positions, shape (K, 2).
            keypoint_conf: Per-keypoint confidences, shape (K,).
        """
        # ORU: restore pre-coast state on re-association
        if self.time_since_update > 0 and self._pre_coast_state is not None:
            self.kf = KeypointKalmanFilter.from_state(
                self._pre_coast_state, base_r=self._base_r
            )
            self._pre_coast_state = None

        self.kf.update(keypoints, keypoint_conf)
        self.obs_history.append((keypoints.copy(), keypoint_conf.copy()))
        self.time_since_update = 0
        self.hit_streak += 1
        self.detected_count += 1

        # Clear merger state on re-match
        self.merger_partner_id = None
        self.merger_frames = 0

        # State transition: TENTATIVE -> CONFIRMED
        if self.state == TrackState.TENTATIVE and self.hit_streak >= self.n_init:
            self.state = TrackState.CONFIRMED

    def attempt_ocr(self, sigmas: np.ndarray, ocr_threshold: float = 0.5) -> bool:
        """OCR: scan observation history for a stable past observation.

        Computes OKS between predicted keypoints and each stored
        observation. If OKS exceeds ``ocr_threshold``, applies that
        observation as a KF update to stabilize the coasting track.

        Args:
            sigmas: Per-keypoint OKS sigma values, shape (K,).
            ocr_threshold: Minimum OKS for recovery acceptance.

        Returns:
            True if a recovery update was applied, False otherwise.
        """
        if not self.obs_history:
            return False

        pred = self.kf.predicted_keypoints  # (K, 2)
        pred_kpts = pred[np.newaxis, :, :]  # (1, K, 2)
        k = self.n_keypoints

        for obs, confs in reversed(self.obs_history):
            det_kpts = obs[np.newaxis, :, :]  # (1, K, 2)
            det_confs = confs[np.newaxis, :]  # (1, K)
            # Scale from keypoint spread (matches source implementation)
            scale = float(np.sqrt(np.sum(np.std(obs, axis=0) ** 2) * k + 1.0))
            det_scales = np.array([scale])

            oks_val = oks_cost_matrix(
                pred_kpts, det_kpts, det_confs, det_scales, sigmas
            )[0, 0]

            if oks_val > ocr_threshold:
                self.kf.update(obs, confs)
                return True

        return False

    @property
    def predicted_keypoints(self) -> np.ndarray:
        """Current estimated keypoint positions, shape (K, 2)."""
        return self.kf.predicted_keypoints

    @property
    def predicted_velocities(self) -> np.ndarray:
        """Current estimated keypoint velocities, shape (K, 2)."""
        return self.kf.predicted_velocities
