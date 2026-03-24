"""Tests for tracker engine: _Track state machine and KeypointTracker."""

import numpy as np
import pytest

from oksort.tracker import _Track
from oksort.types import TrackState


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
