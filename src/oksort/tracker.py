"""Tracker engine: internal track state machine and public KeypointTracker API."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cost import combined_cost_matrix, oks_cost_matrix
from .kalman import KeypointKalmanFilter
from .types import Detection, Track, TrackState, validate_sigmas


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
        base_r: float = 10.0,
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


# Out-of-frame culling margin in pixels
_OOF_MARGIN: float = 50.0


class KeypointTracker:
    """Multi-object keypoint tracker using OKS similarity and Hungarian assignment.

    Two-phase matching loop with track lifecycle management, ORU/OCR
    occlusion recovery, and merger detection. Accepts arbitrary K keypoints.

    Args:
        n_keypoints: Number of keypoints per detection (K).
        max_age: Frames to coast before deleting a track.
        n_init: Consecutive hits to confirm a tentative track.
        det_thresh: Floor detection confidence; detections below are discarded.
        track_thresh: High/low confidence split for two-phase matching.
            Defaults to ``det_thresh``.
        birth_thresh: Minimum confidence for unmatched Phase 1 detections
            to birth new tracks. Defaults to ``det_thresh``.
        base_r: Base measurement noise for the Kalman filter.
        lambda_ocm: Weight for OCM term in cost matrix.
        sigmas: Per-keypoint OKS sigma values, shape (K,).
            None for uniform default (0.05).
        match_cost_threshold: Maximum cost for a valid match.
        ocr_threshold: Minimum OKS for OCR recovery acceptance.
        max_match_distance: Maximum reference keypoint distance for match
            gating.
        merger_distance: Maximum reference keypoint distance to flag
            merger state.
        merger_max_age: Extended max_age for tracks in merger state.
        heading_indices: Tuple (idx_from, idx_to) for OCM heading vector.
            None disables OCM (cost = 1 - OKS only).
        reference_keypoint_index: Keypoint index used for distance gating,
            merger detection, and out-of-frame culling.
        frame_size: Image dimensions (width, height) for out-of-frame
            culling. None disables culling.
    """

    def __init__(
        self,
        n_keypoints: int,
        *,
        max_age: int = 30,
        n_init: int = 3,
        det_thresh: float = 0.05,
        track_thresh: float | None = 0.3,
        birth_thresh: float | None = 0.5,
        base_r: float = 10.0,
        lambda_ocm: float = 0.2,
        sigmas: np.ndarray | None = None,
        match_cost_threshold: float = 1.2,
        ocr_threshold: float = 0.5,
        max_match_distance: float = 75.0,
        merger_distance: float = 30.0,
        merger_max_age: int = 90,
        heading_indices: tuple[int, int] | None = None,
        reference_keypoint_index: int = 0,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        self._n_keypoints = n_keypoints
        self._max_age = max_age
        self._n_init = n_init
        self._det_thresh = det_thresh
        self._track_thresh = track_thresh if track_thresh is not None else det_thresh
        self._birth_thresh = birth_thresh if birth_thresh is not None else det_thresh
        self._base_r = base_r
        self._lambda_ocm = lambda_ocm
        self._sigmas = validate_sigmas(sigmas, n_keypoints)
        self._match_cost_threshold = match_cost_threshold
        self._ocr_threshold = ocr_threshold
        self._max_match_distance = max_match_distance
        self._merger_distance = merger_distance
        self._merger_max_age = merger_max_age
        self._heading_indices = heading_indices
        self._ref_kp_idx = reference_keypoint_index
        self._frame_size = frame_size

        self._next_track_id: int = 0
        self._active_tracks: dict[int, _Track] = {}
        # Per-track info from last matched detection: (keypoint_conf, det_confidence, scale)
        self._last_det_info: dict[int, tuple[np.ndarray, float | None, float]] = {}

    def _get_det_confidence(self, det: Detection) -> float:
        """Compute effective detection confidence.

        Args:
            det: Detection object.

        Returns:
            det_confidence if set, otherwise mean of keypoint_conf.
        """
        if det.det_confidence is not None:
            return det.det_confidence
        return float(np.mean(det.keypoint_conf))

    def _run_matching(
        self,
        track_ids: list[int],
        det_list: list[Detection],
        det_indices: list[int],
    ) -> list[tuple[int, int]]:
        """Run Hungarian matching between tracks and detections.

        Args:
            track_ids: Track IDs to match against.
            det_list: Full list of valid detections.
            det_indices: Indices into det_list for this matching phase.

        Returns:
            List of (track_id, det_index) matched pairs.
        """
        if not track_ids or not det_indices:
            return []

        # Stack predicted keypoints from tracks: (N, K, 2)
        pred_kps = np.stack(
            [self._active_tracks[tid].predicted_keypoints for tid in track_ids]
        )

        # Stack detection data: (M, K, 2), (M, K), (M,)
        det_kps = np.stack([det_list[i].keypoints for i in det_indices])
        det_conf = np.stack([det_list[i].keypoint_conf for i in det_indices])
        scales = np.array([det_list[i].scale for i in det_indices])

        # Build cost matrix
        cost = combined_cost_matrix(
            pred_kps,
            det_kps,
            det_conf,
            scales,
            self._sigmas,
            heading_indices=self._heading_indices,
            lambda_ocm=self._lambda_ocm,
        )

        # Compute reference keypoint distances for gating: (N, M)
        ref_idx = self._ref_kp_idx
        pred_ref = pred_kps[:, ref_idx, :]  # (N, 2)
        det_ref = det_kps[:, ref_idx, :]  # (M, 2)
        distances = np.linalg.norm(
            pred_ref[:, np.newaxis, :] - det_ref[np.newaxis, :, :], axis=-1
        )  # (N, M)

        # Apply gating using a large sentinel instead of inf
        # (linear_sum_assignment raises on all-inf matrices)
        _GATE_SENTINEL = 1e6
        gated = cost.copy()
        gated[distances > self._max_match_distance] = _GATE_SENTINEL
        gated[cost > self._match_cost_threshold] = _GATE_SENTINEL

        # Hungarian assignment
        row_idx, col_idx = linear_sum_assignment(gated)

        # Filter out gated assignments
        matches: list[tuple[int, int]] = []
        for r, c in zip(row_idx, col_idx, strict=False):
            if gated[r, c] < _GATE_SENTINEL:
                matches.append((track_ids[r], det_indices[c]))

        return matches

    def update(self, detections: list[Detection]) -> list[Track]:
        """Process one frame of detections.

        Runs the full per-frame loop: filter, split, predict, two-phase
        match, birth, death, and returns Track snapshots for all active tracks.

        Args:
            detections: List of Detection objects for this frame.

        Returns:
            List of Track snapshots for all active tracks (tentative,
            confirmed, lost, merger).
        """
        # 1. Compute effective confidence and filter by det_thresh
        valid_dets: list[Detection] = []
        det_confidences: list[float] = []
        for det in detections:
            conf = self._get_det_confidence(det)
            if conf >= self._det_thresh:
                valid_dets.append(det)
                det_confidences.append(conf)

        # 2. Split into high/low confidence
        high_conf_indices: list[int] = []
        low_conf_indices: list[int] = []
        for i, conf in enumerate(det_confidences):
            if conf >= self._track_thresh:
                high_conf_indices.append(i)
            else:
                low_conf_indices.append(i)

        # 3. Predict all active tracks
        track_ids = list(self._active_tracks.keys())
        for tid in track_ids:
            self._active_tracks[tid].kf.predict()

        # 4. Snapshot time_since_update BEFORE matching
        pre_match_tsu: dict[int, int] = {
            tid: self._active_tracks[tid].time_since_update for tid in track_ids
        }

        matched_track_ids: set[int] = set()
        matched_det_indices: set[int] = set()

        # 5. Phase 1: high-conf dets vs ALL tracks
        p1_matches = self._run_matching(track_ids, valid_dets, high_conf_indices)
        for tid, det_idx in p1_matches:
            det = valid_dets[det_idx]
            trk = self._active_tracks[tid]
            trk.match_update(det.keypoints, det.keypoint_conf)
            self._last_det_info[tid] = (
                det.keypoint_conf.copy(),
                det_confidences[det_idx],
                det.scale,
            )
            matched_track_ids.add(tid)
            matched_det_indices.add(det_idx)

        # 6. Phase 2: low-conf dets vs recently-active unmatched tracks
        p2_track_ids = [
            tid
            for tid in track_ids
            if tid not in matched_track_ids and pre_match_tsu[tid] == 0
        ]
        unmatched_low = [i for i in low_conf_indices if i not in matched_det_indices]

        p2_matches = self._run_matching(p2_track_ids, valid_dets, unmatched_low)
        for tid, det_idx in p2_matches:
            det = valid_dets[det_idx]
            trk = self._active_tracks[tid]
            trk.match_update(det.keypoints, det.keypoint_conf)
            self._last_det_info[tid] = (
                det.keypoint_conf.copy(),
                det_confidences[det_idx],
                det.scale,
            )
            matched_track_ids.add(tid)
            matched_det_indices.add(det_idx)

        # 7. Unmatched tracks: merger detection, coast, OCR
        # Collect matched track reference keypoint positions
        ref_idx = self._ref_kp_idx
        matched_ref_positions: dict[int, np.ndarray] = {}
        for mtid in matched_track_ids:
            mtrk = self._active_tracks[mtid]
            matched_ref_positions[mtid] = mtrk.predicted_keypoints[ref_idx]

        for tid in track_ids:
            if tid in matched_track_ids:
                continue
            trk = self._active_tracks[tid]

            # Merger detection
            pred_ref = trk.predicted_keypoints[ref_idx]
            is_merger = False
            for mtid, mpos in matched_ref_positions.items():
                if np.linalg.norm(pred_ref - mpos) < self._merger_distance:
                    trk.merger_partner_id = mtid
                    trk.merger_frames += 1
                    is_merger = True
                    break

            if not is_merger:
                trk.merger_partner_id = None
                trk.merger_frames = 0

            trk.mark_missed()

            # OCR attempt for confirmed coasting tracks
            if trk.state == TrackState.CONFIRMED:
                trk.attempt_ocr(self._sigmas, self._ocr_threshold)

        # 8. Birth: unmatched high-conf dets with conf >= birth_thresh
        for c in high_conf_indices:
            if c in matched_det_indices:
                continue
            det = valid_dets[c]
            if det_confidences[c] < self._birth_thresh:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            trk = _Track(
                track_id=tid,
                n_keypoints=self._n_keypoints,
                initial_keypoints=det.keypoints,
                initial_keypoint_conf=det.keypoint_conf,
                n_init=self._n_init,
                base_r=self._base_r,
            )
            self._active_tracks[tid] = trk
            self._last_det_info[tid] = (
                det.keypoint_conf.copy(),
                det_confidences[c],
                det.scale,
            )

        # 9. Death: cull tracks exceeding max_age or out of frame
        dead_ids: list[int] = []
        for tid, trk in self._active_tracks.items():
            effective_max_age = self._max_age
            if trk.merger_partner_id is not None:
                effective_max_age = self._merger_max_age
            if trk.time_since_update > effective_max_age:
                dead_ids.append(tid)
                continue

            # Out-of-frame culling
            if self._frame_size is not None and trk.time_since_update > 0:
                pred_ref = trk.predicted_keypoints[ref_idx]
                w, h = self._frame_size
                if (
                    pred_ref[0] < -_OOF_MARGIN
                    or pred_ref[1] < -_OOF_MARGIN
                    or pred_ref[0] > w + _OOF_MARGIN
                    or pred_ref[1] > h + _OOF_MARGIN
                ):
                    dead_ids.append(tid)

        for tid in dead_ids:
            del self._active_tracks[tid]
            self._last_det_info.pop(tid, None)

        # 10. Build Track snapshots for all active tracks
        result: list[Track] = []
        for tid, trk in self._active_tracks.items():
            # Compute visible state
            if trk.merger_partner_id is not None:
                visible_state = TrackState.MERGER
            elif trk.time_since_update > 0 and trk.state == TrackState.CONFIRMED:
                visible_state = TrackState.LOST
            else:
                visible_state = trk.state

            # Get last detection info
            info = self._last_det_info.get(tid)
            if info is not None:
                kp_conf, det_conf, scale = info
            else:
                kp_conf = np.zeros(self._n_keypoints)
                det_conf = None
                scale = 1.0

            # For coasting tracks, use zeros for keypoint_conf
            if trk.time_since_update > 0:
                kp_conf = np.zeros(self._n_keypoints)

            result.append(
                Track(
                    track_id=trk.track_id,
                    keypoints=trk.predicted_keypoints,
                    keypoint_conf=kp_conf,
                    state=visible_state,
                    det_confidence=det_conf if trk.time_since_update == 0 else None,
                    scale=scale,
                    velocities=trk.predicted_velocities,
                    age=trk.time_since_update,
                    hit_streak=trk.hit_streak,
                    detected_count=trk.detected_count,
                )
            )

        return result
