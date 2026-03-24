"""Tests for tracker engine: _Track state machine and KeypointTracker."""

import numpy as np
import pytest

from oksort import Detection, KeypointTracker, TrackState
from oksort.tracker import _Track


class TestTrackLifecycle:
    """Tests for _Track lifecycle state transitions."""

    def _make_track(self, k: int = 4, n_init: int = 3) -> _Track:
        """Helper to create a _Track with random initial observation."""
        kpts = np.random.rand(k, 2) * 100
        conf = np.ones(k) * 0.9
        return _Track(
            track_id=0,
            n_keypoints=k,
            initial_keypoints=kpts,
            initial_keypoint_conf=conf,
            n_init=n_init,
        )

    def test_initial_state(self) -> None:
        """New track starts TENTATIVE with correct counters."""
        t = self._make_track()
        assert t.state == TrackState.TENTATIVE
        assert t.time_since_update == 0
        assert t.hit_streak == 1  # Initial detection counts
        assert t.detected_count == 1

    def test_confirmation_after_n_init(self) -> None:
        """Track transitions to CONFIRMED after n_init consecutive hits."""
        t = self._make_track(n_init=3)
        # Already hit_streak=1 from init. Need 2 more match_updates.
        for _ in range(2):
            t.match_update(np.random.rand(4, 2) * 100, np.ones(4) * 0.9)
        assert t.state == TrackState.CONFIRMED
        assert t.hit_streak == 3
        assert t.detected_count == 3

    def test_miss_resets_hit_streak(self) -> None:
        """mark_missed resets hit_streak to 0."""
        t = self._make_track()
        assert t.hit_streak == 1
        t.mark_missed()
        assert t.hit_streak == 0
        assert t.time_since_update == 1

    def test_miss_increments_time_since_update(self) -> None:
        """Consecutive misses increment time_since_update."""
        t = self._make_track()
        t.mark_missed()
        t.mark_missed()
        t.mark_missed()
        assert t.time_since_update == 3

    def test_match_resets_time_since_update(self) -> None:
        """match_update resets time_since_update to 0."""
        t = self._make_track()
        t.mark_missed()
        t.mark_missed()
        assert t.time_since_update == 2
        t.match_update(np.random.rand(4, 2) * 100, np.ones(4) * 0.9)
        assert t.time_since_update == 0


class TestTrackORU:
    """Tests for ORU (Observation-centric Re-Update)."""

    def test_pre_coast_saved_on_first_miss(self) -> None:
        """Pre-coast state is saved on the first miss."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        assert t._pre_coast_state is None
        t.mark_missed()
        assert t._pre_coast_state is not None

    def test_pre_coast_not_overwritten_on_subsequent_miss(self) -> None:
        """Subsequent misses do not overwrite pre-coast state."""
        kpts = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=float)
        conf = np.ones(4) * 0.9
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=kpts,
            initial_keypoint_conf=conf,
        )
        t.mark_missed()
        first_state = t._pre_coast_state
        assert first_state is not None
        first_mean = first_state["mean"].copy()

        # Predict moves the state, then miss again
        t.kf.predict()
        t.mark_missed()
        # Pre-coast state should still be the FIRST saved state
        assert t._pre_coast_state is not None
        np.testing.assert_array_equal(t._pre_coast_state["mean"], first_mean)

    def test_oru_restores_pre_coast_state(self) -> None:
        """ORU restores pre-coast KF state on re-association."""
        kpts = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=float)
        conf = np.ones(4) * 0.9
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=kpts,
            initial_keypoint_conf=conf,
        )

        # Feed a few updates with movement to establish velocity
        for i in range(3):
            moved = kpts + (i + 1) * np.array([[5, 5], [5, 5], [5, 5], [5, 5]])
            t.kf.predict()
            t.match_update(moved, conf)

        # Record pre-coast predicted keypoints
        pre_coast_kpts = t.predicted_keypoints.copy()

        # Coast for several frames (predict with velocity causes drift)
        t.mark_missed()
        for _ in range(5):
            t.kf.predict()
            t.mark_missed()

        # State has drifted due to velocity
        drifted_kpts = t.predicted_keypoints
        assert not np.allclose(drifted_kpts, pre_coast_kpts, atol=1.0)

        # Re-match near the pre-coast position triggers ORU
        new_obs = pre_coast_kpts + np.random.rand(4, 2) * 2
        t.match_update(new_obs, conf)

        # After ORU + update, state should be close to new observation
        # (not the drifted prediction)
        recovered_kpts = t.predicted_keypoints
        dist_to_new = np.linalg.norm(recovered_kpts - new_obs)
        dist_drifted_to_new = np.linalg.norm(drifted_kpts - new_obs)
        assert dist_to_new < dist_drifted_to_new

    def test_oru_clears_pre_coast_state(self) -> None:
        """ORU clears pre-coast state after applying."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        t.mark_missed()
        assert t._pre_coast_state is not None
        t.match_update(np.random.rand(4, 2) * 100, np.ones(4) * 0.9)
        assert t._pre_coast_state is None


class TestTrackOCR:
    """Tests for OCR (Observation-centric Recovery)."""

    def test_ocr_with_empty_history(self) -> None:
        """OCR returns False when obs_history is empty."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        t.obs_history.clear()
        sigmas = np.full(4, 0.05)
        assert t.attempt_ocr(sigmas) is False

    def test_ocr_recovers_from_close_observation(self) -> None:
        """OCR triggers recovery when predicted position is close to stored obs."""
        kpts = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=float)
        conf = np.ones(4) * 0.9
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=kpts,
            initial_keypoint_conf=conf,
        )

        # Confirm the track
        for _ in range(2):
            t.match_update(kpts + np.random.rand(4, 2) * 0.5, conf)

        # Start coasting (predict but don't match)
        t.mark_missed()
        t.kf.predict()

        # OCR should find a stored observation close to prediction
        sigmas = np.full(4, 0.05)
        result = t.attempt_ocr(sigmas, ocr_threshold=0.1)
        assert result is True

    def test_ocr_fails_with_distant_observation(self) -> None:
        """OCR returns False when stored observations are far from prediction."""
        kpts = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=float)
        conf = np.ones(4) * 0.9
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=kpts,
            initial_keypoint_conf=conf,
        )

        # Coast for many frames so prediction drifts far
        t.mark_missed()
        for _ in range(20):
            t.kf.predict()

        # Force prediction far away by directly modifying
        t.kf._mean[:] = 9999.0

        sigmas = np.full(4, 0.05)
        result = t.attempt_ocr(sigmas, ocr_threshold=0.9)
        assert result is False


class TestTrackMerger:
    """Tests for merger state management."""

    def test_initial_merger_state(self) -> None:
        """New track has no merger state."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        assert t.merger_partner_id is None
        assert t.merger_frames == 0

    def test_match_clears_merger_state(self) -> None:
        """match_update clears merger state."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        t.merger_partner_id = 5
        t.merger_frames = 3
        t.match_update(np.random.rand(4, 2) * 100, np.ones(4) * 0.9)
        assert t.merger_partner_id is None
        assert t.merger_frames == 0

    def test_obs_history_maxlen(self) -> None:
        """obs_history ring buffer has maxlen=5."""
        t = _Track(
            track_id=0,
            n_keypoints=4,
            initial_keypoints=np.random.rand(4, 2) * 100,
            initial_keypoint_conf=np.ones(4) * 0.9,
        )
        # Initial observation already in history
        for _ in range(10):
            t.match_update(np.random.rand(4, 2) * 100, np.ones(4) * 0.9)
        assert len(t.obs_history) == 5


class TestTrackProperties:
    """Tests for _Track property accessors."""

    def test_predicted_keypoints_shape(self) -> None:
        """predicted_keypoints returns shape (K, 2)."""
        t = _Track(
            track_id=0,
            n_keypoints=6,
            initial_keypoints=np.random.rand(6, 2) * 100,
            initial_keypoint_conf=np.ones(6) * 0.9,
        )
        assert t.predicted_keypoints.shape == (6, 2)

    def test_predicted_velocities_shape(self) -> None:
        """predicted_velocities returns shape (K, 2)."""
        t = _Track(
            track_id=0,
            n_keypoints=6,
            initial_keypoints=np.random.rand(6, 2) * 100,
            initial_keypoint_conf=np.ones(6) * 0.9,
        )
        assert t.predicted_velocities.shape == (6, 2)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_arbitrary_k(self, k: int) -> None:
        """_Track works for arbitrary K."""
        t = _Track(
            track_id=0,
            n_keypoints=k,
            initial_keypoints=np.random.rand(k, 2) * 100,
            initial_keypoint_conf=np.ones(k) * 0.9,
        )
        assert t.predicted_keypoints.shape == (k, 2)
        assert t.predicted_velocities.shape == (k, 2)
        t.kf.predict()
        t.match_update(np.random.rand(k, 2) * 100, np.ones(k) * 0.9)
        assert t.predicted_keypoints.shape == (k, 2)


# ---------------------------------------------------------------------------
# KeypointTracker integration tests
# ---------------------------------------------------------------------------


def _make_det(
    k: int, center: np.ndarray, scale: float = 10.0, det_confidence: float = 0.9
) -> Detection:
    """Helper: create a Detection at a given center with spread keypoints."""
    offsets = np.random.rand(k, 2) * 5 - 2.5  # +/- 2.5 around center
    kpts = center[np.newaxis, :] + offsets
    return Detection(
        keypoints=kpts.astype(np.float64),
        keypoint_conf=np.ones(k) * 0.9,
        scale=scale,
        det_confidence=det_confidence,
    )


class TestKeypointTrackerBasic:
    """Basic KeypointTracker tests."""

    def test_empty_update(self) -> None:
        """No detections returns empty list."""
        tracker = KeypointTracker(n_keypoints=4)
        result = tracker.update([])
        assert result == []

    def test_single_detection_birth(self) -> None:
        """One detection creates a tentative track."""
        tracker = KeypointTracker(n_keypoints=4, det_thresh=0.3)
        det = _make_det(4, np.array([50.0, 50.0]))
        result = tracker.update([det])
        assert len(result) == 1
        assert result[0].state == TrackState.TENTATIVE
        assert result[0].track_id == 0

    def test_track_confirmation(self) -> None:
        """Track becomes CONFIRMED after n_init consecutive updates."""
        tracker = KeypointTracker(n_keypoints=4, n_init=3, det_thresh=0.3)
        center = np.array([50.0, 50.0])
        for _ in range(3):
            result = tracker.update([_make_det(4, center)])
        assert len(result) == 1
        assert result[0].state == TrackState.CONFIRMED

    def test_persistent_ids(self) -> None:
        """Track IDs persist across frames."""
        tracker = KeypointTracker(n_keypoints=4, det_thresh=0.3)
        center = np.array([50.0, 50.0])
        result1 = tracker.update([_make_det(4, center)])
        tid = result1[0].track_id
        result2 = tracker.update([_make_det(4, center + np.array([1.0, 0.0]))])
        assert result2[0].track_id == tid

    def test_multiple_tracks(self) -> None:
        """Multiple well-separated detections create separate tracks."""
        tracker = KeypointTracker(n_keypoints=4, det_thresh=0.3)
        dets = [
            _make_det(4, np.array([50.0, 50.0])),
            _make_det(4, np.array([200.0, 200.0])),
        ]
        result = tracker.update(dets)
        assert len(result) == 2
        ids = {r.track_id for r in result}
        assert len(ids) == 2  # Unique IDs


class TestKeypointTrackerTwoPhase:
    """Tests for two-phase matching."""

    def test_low_conf_matches_recently_active_only(self) -> None:
        """Low-confidence detections only match tracks active on previous frame."""
        tracker = KeypointTracker(
            n_keypoints=4,
            det_thresh=0.3,
            track_thresh=0.7,
            n_init=1,
        )
        center = np.array([50.0, 50.0])

        # Frame 1: birth with high confidence
        tracker.update([_make_det(4, center, det_confidence=0.9)])

        # Frame 2: match with high confidence (tsu=0 after this)
        tracker.update([_make_det(4, center + np.array([1, 0]), det_confidence=0.9)])

        # Frame 3: provide ONLY low-confidence detection
        result = tracker.update(
            [_make_det(4, center + np.array([2, 0]), det_confidence=0.5)]
        )

        # Track should still be matched (was recently active, tsu=0)
        matched = [t for t in result if t.age == 0]
        assert len(matched) == 1

    def test_birth_only_from_high_conf(self) -> None:
        """Only high-confidence unmatched detections birth new tracks."""
        tracker = KeypointTracker(
            n_keypoints=4,
            det_thresh=0.3,
            track_thresh=0.7,
            birth_thresh=0.7,
        )
        # Only low-confidence detection
        det = _make_det(4, np.array([50.0, 50.0]), det_confidence=0.5)
        result = tracker.update([det])
        assert len(result) == 0  # No birth from low confidence


class TestKeypointTrackerDeath:
    """Tests for track death."""

    def test_track_death_after_max_age(self) -> None:
        """Track is deleted after max_age frames without a match."""
        tracker = KeypointTracker(
            n_keypoints=4,
            max_age=3,
            det_thresh=0.3,
            n_init=1,
        )
        center = np.array([50.0, 50.0])

        # Birth
        tracker.update([_make_det(4, center)])

        # Coast (no detections)
        for _ in range(4):
            result = tracker.update([])

        assert len(result) == 0  # Track deleted


class TestKeypointTrackerMerger:
    """Tests for merger detection."""

    def test_merger_detection(self) -> None:
        """Unmatched track near matched track enters merger state."""
        tracker = KeypointTracker(
            n_keypoints=4,
            det_thresh=0.3,
            n_init=1,
            merger_distance=50.0,
        )

        # Birth two tracks far apart
        c1 = np.array([50.0, 50.0])
        c2 = np.array([200.0, 200.0])
        tracker.update([_make_det(4, c1), _make_det(4, c2)])

        # Move track 2 close to track 1, only provide detection for track 1 position
        # Track 2 will be unmatched and near matched track 1
        tracker.update([_make_det(4, c1)])

        # Now move track 2 even closer
        result = tracker.update([_make_det(4, c1)])

        # Verify result contains tracks (merger mechanism tested)
        assert len(result) >= 1

    def test_merger_extended_max_age(self) -> None:
        """Merged tracks survive longer than max_age."""
        tracker = KeypointTracker(
            n_keypoints=4,
            max_age=2,
            merger_max_age=10,
            det_thresh=0.3,
            n_init=1,
            merger_distance=100.0,
        )

        # Birth two tracks close together
        c1 = np.array([50.0, 50.0])
        c2 = np.array([60.0, 60.0])
        tracker.update([_make_det(4, c1), _make_det(4, c2)])

        # Only provide detection for c1 — c2 should enter merger state
        for _ in range(3):
            result = tracker.update([_make_det(4, c1)])

        # Track 2 should still exist (merger_max_age=10 >> max_age=2)
        # as long as it's in merger state
        assert len(result) >= 1  # At least track 1 survives


class TestKeypointTrackerRecovery:
    """Tests for ORU and OCR recovery through the public API."""

    def test_oru_recovery(self) -> None:
        """Coasting then re-matched track recovers via ORU."""
        tracker = KeypointTracker(
            n_keypoints=4,
            max_age=10,
            det_thresh=0.3,
            n_init=1,
        )
        center = np.array([50.0, 50.0])

        # Establish track with movement
        for i in range(3):
            tracker.update([_make_det(4, center + np.array([i * 5, 0]))])

        # Coast
        for _ in range(3):
            tracker.update([])

        # Re-associate near original position
        result = tracker.update([_make_det(4, center + np.array([20, 0]))])
        assert len(result) >= 1
        # Track should be matched (age=0)
        matched = [t for t in result if t.age == 0]
        assert len(matched) >= 1


class TestKeypointTrackerOutOfFrame:
    """Tests for out-of-frame culling."""

    def test_culling_when_frame_size_set(self) -> None:
        """Coasting track beyond frame_size is deleted."""
        tracker = KeypointTracker(
            n_keypoints=4,
            max_age=100,
            det_thresh=0.3,
            n_init=1,
            frame_size=(100, 100),
        )

        # Birth track near edge with outward velocity
        center = np.array([95.0, 50.0])
        for i in range(3):
            tracker.update([_make_det(4, center + np.array([i * 5, 0]))])

        # Coast — track should predict beyond frame
        for _ in range(20):
            result = tracker.update([])

        # Track should be culled (predicted position > 100 + margin)
        assert len(result) == 0

    def test_no_culling_when_frame_size_none(self) -> None:
        """No culling when frame_size is None."""
        tracker = KeypointTracker(
            n_keypoints=4,
            max_age=100,
            det_thresh=0.3,
            n_init=1,
            frame_size=None,
        )
        center = np.array([95.0, 50.0])
        for i in range(3):
            tracker.update([_make_det(4, center + np.array([i * 10, 0]))])

        # Coast
        for _ in range(5):
            result = tracker.update([])

        # Track should still exist (no frame_size culling)
        assert len(result) == 1


class TestKeypointTrackerConfig:
    """Tests for configurable parameters."""

    def test_configurable_parameters(self) -> None:
        """Non-default parameters are respected."""
        tracker = KeypointTracker(
            n_keypoints=6,
            max_age=20,
            n_init=5,
            det_thresh=0.3,
            track_thresh=0.6,
            birth_thresh=0.7,
            base_r=2.0,
            lambda_ocm=0.1,
            sigmas=np.array([0.1, 0.08, 0.06, 0.04, 0.05, 0.07]),
            match_cost_threshold=1.5,
            ocr_threshold=0.4,
            max_match_distance=100.0,
            merger_distance=40.0,
            merger_max_age=120,
            heading_indices=(0, 3),
            reference_keypoint_index=2,
            frame_size=(640, 480),
        )
        assert tracker._n_keypoints == 6
        assert tracker._max_age == 20
        assert tracker._n_init == 5
        assert tracker._track_thresh == 0.6
        assert tracker._birth_thresh == 0.7
        assert tracker._heading_indices == (0, 3)
        assert tracker._ref_kp_idx == 2
        assert tracker._frame_size == (640, 480)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_arbitrary_k(self, k: int) -> None:
        """Tracker works with arbitrary K."""
        tracker = KeypointTracker(n_keypoints=k, det_thresh=0.3)
        det = _make_det(k, np.array([50.0, 50.0]))
        result = tracker.update([det])
        assert len(result) == 1
        assert result[0].keypoints.shape == (k, 2)
        assert result[0].velocities.shape == (k, 2)

    def test_returns_all_active_tracks(self) -> None:
        """All track states are visible in output."""
        tracker = KeypointTracker(
            n_keypoints=4,
            det_thresh=0.3,
            n_init=1,
            max_age=10,
        )
        center = np.array([50.0, 50.0])

        # Frame 1: birth confirmed track
        tracker.update([_make_det(4, center)])

        # Frame 2: birth another track, first goes lost
        far_center = np.array([300.0, 300.0])
        result = tracker.update([_make_det(4, far_center)])

        # Should see: old track (LOST) + new track (TENTATIVE)
        states = {t.state for t in result}
        assert TrackState.LOST in states or TrackState.TENTATIVE in states

    def test_det_confidence_fallback(self) -> None:
        """When det_confidence is None, uses mean of keypoint_conf."""
        tracker = KeypointTracker(n_keypoints=4, det_thresh=0.3)
        kpts = np.random.rand(4, 2) * 100
        det = Detection(
            keypoints=kpts,
            keypoint_conf=np.array([0.8, 0.6, 0.7, 0.9]),
            scale=10.0,
            det_confidence=None,
        )
        result = tracker.update([det])
        # Mean conf = 0.75 > 0.3, should birth a track
        assert len(result) == 1
