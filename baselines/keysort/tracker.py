"""KeySORT multi-object tracker with hierarchical Kalman filter and Hungarian assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from oksort import Detection, Track, TrackState

from .kalman import HierarchicalKalmanFilter


class _KSTrack:
    """Per-track internal state for KeySORT.

    Wraps HierarchicalKalmanFilter with lifecycle management, imputation
    of missing keypoints, and running observation frequency tracking.

    Args:
        track_id: Unique integer identifier.
        kf: Initialized HierarchicalKalmanFilter.
        n_keypoints: Number of keypoints K.
        initial_det: The Detection that created this track.
        n_init: Consecutive hits required for TENTATIVE -> CONFIRMED.
    """

    def __init__(
        self,
        track_id: int,
        kf: HierarchicalKalmanFilter,
        n_keypoints: int,
        initial_det: Detection,
        n_init: int = 3,
    ) -> None:
        self.track_id = track_id
        self.kf = kf
        self.n_keypoints = n_keypoints
        self.n_init = n_init
        self.state = TrackState.TENTATIVE

        self.age: int = 0  # frames since last match (0 = just matched)
        self.hit_streak: int = 1  # consecutive matches (init counts as first)
        self.detected_count: int = 1

        self.last_det: Detection | None = initial_det

        # Running observation frequency per keypoint: init 1.0 (first frame = observed)
        self.kp_freq: np.ndarray = np.ones(n_keypoints)
        # Frames since each keypoint was last observed (0 = observed this frame)
        self.kp_last_seen: np.ndarray = np.zeros(n_keypoints, dtype=int)

    def predict(self) -> None:
        """Advance Kalman filter prediction by one frame."""
        self.kf.predict()

    def match_update(self, det: Detection) -> None:
        """Update track with a matched detection.

        Args:
            det: The matched Detection for this frame.
        """
        observed_mask = det.keypoint_conf > 0.1
        self.kf.update(
            det.keypoints.flatten(),
            det.keypoint_conf,
            observed_mask,
        )

        # Update running observation frequency per keypoint
        observed_float = observed_mask.astype(float)
        self.kp_freq = 0.2 * observed_float + 0.8 * self.kp_freq

        # Reset last-seen counter for observed keypoints
        self.kp_last_seen[observed_mask] = 0
        self.kp_last_seen[~observed_mask] += 1

        self.age = 0
        self.hit_streak += 1
        self.detected_count += 1
        self.last_det = det

        # TENTATIVE -> CONFIRMED transition
        if self.state == TrackState.TENTATIVE and self.hit_streak >= self.n_init:
            self.state = TrackState.CONFIRMED

    def mark_missed(self, impute_max_age: int, impute_freq_thresh: float) -> None:
        """Record a missed frame and impute visible keypoints if eligible.

        Args:
            impute_max_age: Max frames since last seen to allow imputation.
            impute_freq_thresh: Minimum running frequency to allow imputation.
        """
        self.age += 1
        self.hit_streak = 0
        self.kp_last_seen += 1

        # Update observation frequency (all keypoints unobserved)
        self.kp_freq = 0.8 * self.kp_freq

    @property
    def predicted_keypoints(self) -> np.ndarray:
        """Current estimated absolute keypoint positions, shape (K, 2)."""
        return self.kf.get_position()

    @property
    def predicted_velocities(self) -> np.ndarray:
        """Current estimated keypoint velocities, shape (K, 2)."""
        return self.kf.get_velocity()


class KeySortTracker:
    """Multi-object keypoint tracker using hierarchical Kalman and Hungarian assignment.

    Accepts OKSort Detection objects and returns OKSort Track objects.
    Uses Euclidean distance over shared visible keypoints for association.

    Args:
        n_keypoints: Number of keypoints per detection K.
        central_idx: Index of root/central keypoint for Kalman hierarchy.
        edges: Skeleton edges as (parent_idx, child_idx) pairs.
        gate: Max average Euclidean distance for a valid assignment (pixels).
            Defaults to 25.0.
        n_init: Consecutive hits required to confirm a track. Defaults to 3.
        max_age: Frames without match before deleting a track. Defaults to 3.
        impute_max_age: Max frames since last seen to allow imputation.
            Defaults to 3.
        impute_freq_thresh: Minimum running frequency for keypoint imputation.
            Defaults to 0.5.
        base_r: Base measurement noise for the Kalman filter. Defaults to 1.0.
    """

    _next_id_counter: int = 0

    def __init__(
        self,
        n_keypoints: int,
        central_idx: int,
        edges: list[tuple[int, int]],
        gate: float = 25.0,
        n_init: int = 3,
        max_age: int = 3,
        impute_max_age: int = 3,
        impute_freq_thresh: float = 0.5,
        base_r: float = 1.0,
    ) -> None:
        self._n_keypoints = n_keypoints
        self._central_idx = central_idx
        self._edges = edges
        self._gate = gate
        self._n_init = n_init
        self._max_age = max_age
        self._impute_max_age = impute_max_age
        self._impute_freq_thresh = impute_freq_thresh
        self._base_r = base_r

        self._tracks: dict[int, _KSTrack] = {}
        self._next_track_id: int = 0

    def _new_track_id(self) -> int:
        """Allocate the next unique track ID."""
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def _build_kalman(self) -> HierarchicalKalmanFilter:
        """Instantiate a fresh HierarchicalKalmanFilter."""
        return HierarchicalKalmanFilter(
            n_keypoints=self._n_keypoints,
            central_idx=self._central_idx,
            edges=self._edges,
            base_r=self._base_r,
        )

    def _compute_cost_matrix(
        self,
        tracks: list[_KSTrack],
        detections: list[Detection],
    ) -> np.ndarray:
        """Compute average Euclidean distance cost matrix.

        For each (track, detection) pair: compute average Euclidean distance
        over keypoints where BOTH the track has valid position AND the
        detection has conf > 0.1. If no shared keypoints, cost = inf.

        Args:
            tracks: Active tracks.
            detections: Current frame detections.

        Returns:
            Cost matrix of shape (N_tracks, N_dets).
        """
        N = len(tracks)
        M = len(detections)
        cost = np.full((N, M), fill_value=np.inf)

        for i, trk in enumerate(tracks):
            trk_kps = trk.predicted_keypoints  # (K, 2)
            for j, det in enumerate(detections):
                det_mask = det.keypoint_conf > 0.1
                # Both track and detection must have valid position for keypoint
                # (track always has predicted positions, so only check det_mask)
                shared = det_mask  # (K,) bool
                n_shared = int(shared.sum())
                if n_shared == 0:
                    continue
                diffs = trk_kps[shared] - det.keypoints[shared]  # (n_shared, 2)
                dists = np.sqrt(np.sum(diffs**2, axis=1))  # (n_shared,)
                cost[i, j] = float(dists.mean())

        return cost

    def update(self, detections: list[Detection]) -> list[Track]:
        """Process one frame of detections and return updated tracks.

        Steps:
        1. Predict all existing tracks.
        2. Build Euclidean distance cost matrix.
        3. Hungarian assignment, gated at self._gate.
        4. Update matched tracks, age unmatched tracks with imputation.
        5. Birth new tracks from unmatched detections (central kp conf > 0.1).
        6. Kill tracks exceeding max_age.
        7. Return Track snapshots for all active tracks.

        Args:
            detections: List of Detection objects for this frame.

        Returns:
            List of Track snapshots (TENTATIVE, CONFIRMED, LOST).
        """
        # 1. Predict all tracks
        for trk in self._tracks.values():
            trk.predict()

        # 2. Build cost matrix
        track_list = list(self._tracks.values())
        cost = self._compute_cost_matrix(track_list, detections)

        # 3. Hungarian assignment
        matched_trk_indices: set[int] = set()
        matched_det_indices: set[int] = set()

        if len(track_list) > 0 and len(detections) > 0:
            # Replace inf with a large sentinel for linear_sum_assignment
            cost_finite = np.where(np.isinf(cost), 1e9, cost)
            row_idx, col_idx = linear_sum_assignment(cost_finite)
            for r, c in zip(row_idx, col_idx, strict=False):
                if cost[r, c] <= self._gate:
                    matched_trk_indices.add(r)
                    matched_det_indices.add(c)
                    track_list[r].match_update(detections[c])

        # 4. Unmatched tracks: age and impute
        for i, trk in enumerate(track_list):
            if i not in matched_trk_indices:
                trk.mark_missed(self._impute_max_age, self._impute_freq_thresh)

        # 5. Birth: unmatched detections with central kp conf > 0.1
        for j, det in enumerate(detections):
            if j in matched_det_indices:
                continue
            if det.keypoint_conf[self._central_idx] > 0.1:
                tid = self._new_track_id()
                kf = self._build_kalman()
                kf.initiate(det.keypoints.flatten(), det.keypoint_conf)
                ks_track = _KSTrack(
                    track_id=tid,
                    kf=kf,
                    n_keypoints=self._n_keypoints,
                    initial_det=det,
                    n_init=self._n_init,
                )
                self._tracks[tid] = ks_track

        # 6. Kill tracks exceeding max_age
        dead_ids = [
            tid for tid, trk in self._tracks.items() if trk.age >= self._max_age
        ]
        for tid in dead_ids:
            del self._tracks[tid]

        # 7. Build output Track snapshots
        result: list[Track] = []
        for trk in self._tracks.values():
            # Determine visible state
            if trk.state == TrackState.CONFIRMED and trk.age > 0:
                visible_state = TrackState.LOST
            else:
                visible_state = trk.state

            # Keypoint confidence: zeros when coasting
            if trk.age > 0:
                kp_conf = np.zeros(self._n_keypoints)
                det_conf = None
            else:
                kp_conf = (
                    trk.last_det.keypoint_conf.copy()
                    if trk.last_det is not None
                    else np.zeros(self._n_keypoints)
                )
                det_conf = (
                    trk.last_det.det_confidence if trk.last_det is not None else None
                )

            scale = trk.last_det.scale if trk.last_det is not None else 1.0

            result.append(
                Track(
                    track_id=trk.track_id,
                    keypoints=trk.predicted_keypoints.copy(),
                    keypoint_conf=kp_conf,
                    state=visible_state,
                    det_confidence=det_conf,
                    scale=scale,
                    velocities=trk.predicted_velocities.copy(),
                    age=trk.age,
                    hit_streak=trk.hit_streak,
                    detected_count=trk.detected_count,
                )
            )

        return result
