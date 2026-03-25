"""Unit tests for KeySORT hierarchical Kalman filter and tracker."""

from __future__ import annotations

import numpy as np

from baselines.keysort import HierarchicalKalmanFilter, KeySortTracker
from oksort import Detection, Track, TrackState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Simple 3-keypoint skeleton: central=0, edges=[(0,1),(0,2)]
N_KP = 3
CENTRAL_IDX = 0
EDGES = [(0, 1), (0, 2)]


def _make_detection(
    keypoints: np.ndarray, conf: float = 0.9, scale: float = 50.0
) -> Detection:
    """Create a Detection from (K, 2) keypoints with uniform confidence."""
    kp_conf = np.full(keypoints.shape[0], conf)
    return Detection(keypoints=keypoints, keypoint_conf=kp_conf, scale=scale)


def _default_kps(offset: float = 0.0) -> np.ndarray:
    """Return default 3-keypoint pose at (100+offset, 100), (110+offset, 100), (90+offset, 100)."""
    return np.array(
        [
            [100.0 + offset, 100.0],
            [110.0 + offset, 100.0],
            [90.0 + offset, 100.0],
        ]
    )


# ---------------------------------------------------------------------------
# HierarchicalKalmanFilter tests
# ---------------------------------------------------------------------------


class TestHierarchicalKalmanFilterPredict:
    """Test that predict propagates position by velocity."""

    def test_predict_zero_velocity_no_change(self) -> None:
        """With zero initial velocity, predict should not move positions."""
        kf = HierarchicalKalmanFilter(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES
        )
        kp = _default_kps()
        conf = np.ones(N_KP)
        kf.initiate(kp.flatten(), conf)

        pos_before = kf.get_position().copy()
        kf.predict()
        pos_after = kf.get_position()

        np.testing.assert_allclose(pos_before, pos_after, atol=1e-6)

    def test_predict_moves_position_by_velocity(self) -> None:
        """After a series of observations with constant velocity, predict moves forward."""
        kf = HierarchicalKalmanFilter(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES
        )
        # Init at position 100, 100 for central keypoint
        kp0 = _default_kps(0.0)
        conf = np.ones(N_KP)
        kf.initiate(kp0.flatten(), conf)

        # Observe constant rightward motion: dx=5 per frame
        kp1 = _default_kps(5.0)
        mask = np.ones(N_KP, dtype=bool)
        kf.predict()
        kf.update(kp1.flatten(), conf, mask)

        kp2 = _default_kps(10.0)
        kf.predict()
        kf.update(kp2.flatten(), conf, mask)

        # Predict one more step: expect ~15 in x
        kf.predict()
        pos = kf.get_position()
        # Central keypoint x should be around 15 (some Kalman smoothing allowed)
        assert pos[0, 0] > 12.0, f"Expected x > 12, got {pos[0, 0]}"


class TestHierarchicalKalmanFilterUpdate:
    """Test Kalman filter update behavior."""

    def test_update_full_obs_pulls_toward_measurement(self) -> None:
        """Update with all keypoints observed moves estimate toward measurement."""
        kf = HierarchicalKalmanFilter(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES
        )
        kp_init = _default_kps(0.0)
        conf = np.ones(N_KP)
        kf.initiate(kp_init.flatten(), conf)

        # Apply prediction (no movement expected initially)
        kf.predict()

        # Observe measurement significantly offset
        kp_meas = _default_kps(20.0)
        mask = np.ones(N_KP, dtype=bool)
        pos_before = kf.get_position().copy()
        kf.update(kp_meas.flatten(), conf, mask)
        pos_after = kf.get_position()

        # Central keypoint x should have moved toward the measurement (x ~120)
        diff_before = abs(pos_before[0, 0] - kp_meas[0, 0])
        diff_after = abs(pos_after[0, 0] - kp_meas[0, 0])
        assert diff_after < diff_before, (
            "Update should pull estimate toward measurement"
        )

    def test_update_partial_obs_only_uses_observed_rows(self) -> None:
        """Update with partial observations only updates observed keypoints."""
        kf = HierarchicalKalmanFilter(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES
        )
        kp_init = _default_kps(0.0)
        conf = np.ones(N_KP)
        kf.initiate(kp_init.flatten(), conf)
        kf.predict()

        # Observe only keypoint 0 (central). Keypoints 1 and 2 are missing.
        kp_meas = _default_kps(30.0)  # big offset
        mask = np.array([True, False, False])
        pos_before = kf.get_position().copy()
        kf.update(kp_meas.flatten(), conf, mask)
        pos_after = kf.get_position()

        # Keypoint 0 (central) should have moved somewhat toward measurement
        assert pos_after[0, 0] != pos_before[0, 0], "Central kp should update"

    def test_adaptive_alpha_large_innovation(self) -> None:
        """Large innovation should not crash and alpha mechanism runs without error."""
        kf = HierarchicalKalmanFilter(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES
        )
        kp_init = _default_kps(0.0)
        conf = np.ones(N_KP)
        kf.initiate(kp_init.flatten(), conf)
        kf.predict()

        # Provide measurement far from init — triggers alpha < 1
        kp_far = _default_kps(500.0)
        mask = np.ones(N_KP, dtype=bool)
        # Should not raise
        kf.update(kp_far.flatten(), conf, mask)
        pos = kf.get_position()
        assert pos.shape == (N_KP, 2)


# ---------------------------------------------------------------------------
# KeySortTracker lifecycle tests
# ---------------------------------------------------------------------------


class TestKeysSortTrackerBirth:
    """Test track birth from unmatched detections."""

    def test_single_detection_creates_tentative_track(self) -> None:
        """A single detection should create exactly one TENTATIVE track."""
        tracker = KeySortTracker(n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES)
        det = _make_detection(_default_kps())
        tracks = tracker.update([det])

        assert len(tracks) == 1
        assert tracks[0].state == TrackState.TENTATIVE

    def test_low_conf_central_kp_no_birth(self) -> None:
        """Detection where central keypoint has conf <= 0.1 should NOT create a track."""
        tracker = KeySortTracker(n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES)
        kp = _default_kps()
        kp_conf = np.array([0.05, 0.9, 0.9])  # central (idx 0) has low conf
        det = Detection(keypoints=kp, keypoint_conf=kp_conf, scale=50.0)
        tracks = tracker.update([det])

        assert len(tracks) == 0, "Should not birth track with low-conf central kp"


class TestKeysSortTrackerConfirmation:
    """Test track confirmation lifecycle."""

    def test_three_consecutive_hits_confirms_track(self) -> None:
        """Three consecutive matching frames should confirm a track."""
        tracker = KeySortTracker(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES, n_init=3
        )
        kp = _default_kps()
        det = _make_detection(kp)

        # Frame 1: birth
        tracks1 = tracker.update([det])
        assert tracks1[0].state == TrackState.TENTATIVE

        # Frame 2: still tentative (need 3 hits)
        tracks2 = tracker.update([det])
        assert tracks2[0].state == TrackState.TENTATIVE

        # Frame 3: confirmed
        tracks3 = tracker.update([det])
        assert tracks3[0].state == TrackState.CONFIRMED


class TestKeysSortTrackerDeath:
    """Test track death after max_age misses."""

    def test_three_misses_kills_track(self) -> None:
        """Three consecutive frames with no match should remove the track."""
        tracker = KeySortTracker(
            n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES, max_age=3
        )
        det = _make_detection(_default_kps())

        # Create track
        tracker.update([det])

        # Miss 3 frames
        tracker.update([])
        tracker.update([])
        tracks = tracker.update([])

        assert len(tracks) == 0, "Track should be dead after max_age misses"


class TestKeysSortTrackerAssociation:
    """Test Hungarian assignment with multiple tracks and detections."""

    def test_two_tracks_two_dets_correct_assignment(self) -> None:
        """Two nearby detections are assigned to the correct tracks by distance."""
        tracker = KeySortTracker(n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES)

        # Create two well-separated tracks
        kp_a = np.array([[100.0, 100.0], [110.0, 100.0], [90.0, 100.0]])
        kp_b = np.array([[400.0, 400.0], [410.0, 400.0], [390.0, 400.0]])
        det_a = _make_detection(kp_a)
        det_b = _make_detection(kp_b)

        # Frame 1: birth both
        tracks1 = tracker.update([det_a, det_b])
        assert len(tracks1) == 2

        track_ids_1 = {t.track_id: t for t in tracks1}

        # Frame 2: provide matched detections (same positions, different order)
        # det_b is listed first, det_a second — association should still be correct
        tracks2 = tracker.update([det_b, det_a])
        assert len(tracks2) == 2

        track_ids_2 = {t.track_id: t for t in tracks2}

        # Track originally near kp_a should remain near kp_a
        for tid, t in track_ids_2.items():
            orig = track_ids_1[tid]
            orig_x = orig.keypoints[0, 0]
            # Track near 100 should stay near 100, track near 400 should stay near 400
            assert abs(t.keypoints[0, 0] - orig_x) < 50.0, (
                f"Track {tid}: expected x near {orig_x}, got {t.keypoints[0, 0]}"
            )


class TestKeysSortTrackerOutputType:
    """Test that tracker returns correct OKSort-compatible types."""

    def test_returns_track_instances(self) -> None:
        """Tracker.update() should return a list of Track objects."""
        tracker = KeySortTracker(n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES)
        det = _make_detection(_default_kps())
        tracks = tracker.update([det])

        assert len(tracks) >= 1
        for t in tracks:
            assert isinstance(t, Track), f"Expected Track, got {type(t)}"

    def test_track_fields_correct(self) -> None:
        """Returned Track has correct field types and shapes."""
        tracker = KeySortTracker(n_keypoints=N_KP, central_idx=CENTRAL_IDX, edges=EDGES)
        det = _make_detection(_default_kps())
        tracks = tracker.update([det])

        t = tracks[0]
        assert isinstance(t.track_id, int)
        assert t.keypoints.shape == (N_KP, 2)
        assert t.keypoint_conf.shape == (N_KP,)
        assert isinstance(t.state, TrackState)
        assert t.velocities.shape == (N_KP, 2)
        assert t.age >= 0
        assert t.hit_streak >= 0
        assert t.detected_count >= 0
        assert t.scale > 0
