"""Tests for Detection dataclass, Track dataclass, TrackState enum, and sigma validation."""

import numpy as np
import pytest

from oksort import DEFAULT_SIGMA_VALUE, Detection, Track, TrackState, validate_sigmas


class TestDetection:
    """Tests for the Detection frozen dataclass."""

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_valid_detection(self, k: int) -> None:
        """Detection accepts valid keypoints for various K values."""
        det = Detection(
            keypoints=np.random.rand(k, 2),
            keypoint_conf=np.random.rand(k),
            scale=1.0,
        )
        assert det.keypoints.shape == (k, 2)
        assert det.keypoint_conf.shape == (k,)
        assert det.scale == 1.0

    def test_valid_detection_various_scales(self) -> None:
        """Detection accepts various positive scale values."""
        for scale in [0.1, 1.0, 2.5, 100.0]:
            det = Detection(
                keypoints=np.array([[1.0, 2.0], [3.0, 4.0]]),
                keypoint_conf=np.array([0.9, 0.8]),
                scale=scale,
            )
            assert det.scale == scale

    def test_keypoints_wrong_ndim(self) -> None:
        """Detection rejects 1D keypoints."""
        with pytest.raises(ValueError, match="2D"):
            Detection(
                keypoints=np.array([1.0, 2.0, 3.0, 4.0]),
                keypoint_conf=np.array([0.9, 0.8]),
                scale=1.0,
            )

    def test_keypoints_wrong_second_dim(self) -> None:
        """Detection rejects keypoints with shape (K, 3)."""
        with pytest.raises(ValueError, match="\\(K, 2\\)"):
            Detection(
                keypoints=np.random.rand(4, 3),
                keypoint_conf=np.random.rand(4),
                scale=1.0,
            )

    def test_keypoint_conf_length_mismatch(self) -> None:
        """Detection rejects mismatched keypoint_conf length."""
        with pytest.raises(ValueError, match="must match"):
            Detection(
                keypoints=np.random.rand(4, 2),
                keypoint_conf=np.random.rand(3),
                scale=1.0,
            )

    def test_frozen(self) -> None:
        """Detection is immutable."""
        det = Detection(
            keypoints=np.array([[1.0, 2.0]]),
            keypoint_conf=np.array([0.9]),
            scale=1.0,
        )
        with pytest.raises(AttributeError):
            det.scale = 2.0  # type: ignore[misc]

    def test_zero_keypoints(self) -> None:
        """Detection rejects zero keypoints."""
        with pytest.raises(ValueError, match="at least 1"):
            Detection(
                keypoints=np.empty((0, 2)),
                keypoint_conf=np.empty((0,)),
                scale=1.0,
            )

    def test_negative_scale(self) -> None:
        """Detection rejects negative scale."""
        with pytest.raises(ValueError, match="positive"):
            Detection(
                keypoints=np.array([[1.0, 2.0]]),
                keypoint_conf=np.array([0.9]),
                scale=-1.0,
            )

    def test_zero_scale(self) -> None:
        """Detection rejects zero scale."""
        with pytest.raises(ValueError, match="positive"):
            Detection(
                keypoints=np.array([[1.0, 2.0]]),
                keypoint_conf=np.array([0.9]),
                scale=0.0,
            )

    def test_default_det_confidence(self) -> None:
        """Detection defaults det_confidence to None."""
        det = Detection(
            keypoints=np.array([[1.0, 2.0]]),
            keypoint_conf=np.array([0.9]),
            scale=1.0,
        )
        assert det.det_confidence is None

    def test_explicit_det_confidence(self) -> None:
        """Detection stores explicit det_confidence."""
        det = Detection(
            keypoints=np.array([[1.0, 2.0]]),
            keypoint_conf=np.array([0.9]),
            scale=1.0,
            det_confidence=0.85,
        )
        assert det.det_confidence == 0.85

    def test_backward_compat_no_det_confidence(self) -> None:
        """Existing construction without det_confidence still works."""
        det = Detection(
            keypoints=np.random.rand(6, 2),
            keypoint_conf=np.random.rand(6),
            scale=10.0,
        )
        assert det.det_confidence is None
        assert det.scale == 10.0


class TestTrackState:
    """Tests for the TrackState enum."""

    def test_members(self) -> None:
        """TrackState has exactly four members."""
        assert len(TrackState) == 4
        assert TrackState.TENTATIVE.value == "tentative"
        assert TrackState.CONFIRMED.value == "confirmed"
        assert TrackState.LOST.value == "lost"
        assert TrackState.MERGER.value == "merger"

    def test_is_enum(self) -> None:
        """TrackState members are enum instances."""
        assert isinstance(TrackState.TENTATIVE, TrackState)


class TestTrack:
    """Tests for the Track frozen dataclass."""

    def _make_track(self, k: int = 4, **kwargs) -> Track:  # type: ignore[no-untyped-def]
        """Helper to create a valid Track."""
        defaults = {
            "track_id": 0,
            "keypoints": np.random.rand(k, 2),
            "keypoint_conf": np.random.rand(k),
            "state": TrackState.CONFIRMED,
            "det_confidence": 0.9,
            "scale": 10.0,
            "velocities": np.random.rand(k, 2),
            "age": 0,
            "hit_streak": 3,
            "detected_count": 5,
        }
        defaults.update(kwargs)
        return Track(**defaults)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_valid_track(self, k: int) -> None:
        """Track accepts valid data for various K values."""
        t = self._make_track(k=k)
        assert t.keypoints.shape == (k, 2)
        assert t.keypoint_conf.shape == (k,)
        assert t.velocities.shape == (k, 2)

    def test_track_fields(self) -> None:
        """Track exposes all required fields."""
        t = self._make_track(
            track_id=42,
            state=TrackState.LOST,
            det_confidence=None,
            scale=5.0,
            age=3,
            hit_streak=0,
            detected_count=10,
        )
        assert t.track_id == 42
        assert t.state == TrackState.LOST
        assert t.det_confidence is None
        assert t.scale == 5.0
        assert t.age == 3
        assert t.hit_streak == 0
        assert t.detected_count == 10

    def test_frozen(self) -> None:
        """Track is immutable."""
        t = self._make_track()
        with pytest.raises(AttributeError):
            t.track_id = 99  # type: ignore[misc]

    def test_negative_track_id(self) -> None:
        """Track rejects negative track_id."""
        with pytest.raises(ValueError, match="track_id must be >= 0"):
            self._make_track(track_id=-1)

    def test_bad_keypoints_shape(self) -> None:
        """Track rejects wrong keypoints shape."""
        with pytest.raises(ValueError, match="2D"):
            self._make_track(keypoints=np.random.rand(4))

    def test_bad_velocities_shape(self) -> None:
        """Track rejects wrong velocities shape."""
        with pytest.raises(ValueError, match="velocities must have shape"):
            self._make_track(
                k=4,
                velocities=np.random.rand(3, 2),
            )

    def test_negative_age(self) -> None:
        """Track rejects negative age."""
        with pytest.raises(ValueError, match="age must be >= 0"):
            self._make_track(age=-1)

    def test_negative_hit_streak(self) -> None:
        """Track rejects negative hit_streak."""
        with pytest.raises(ValueError, match="hit_streak must be >= 0"):
            self._make_track(hit_streak=-1)

    def test_negative_detected_count(self) -> None:
        """Track rejects negative detected_count."""
        with pytest.raises(ValueError, match="detected_count must be >= 0"):
            self._make_track(detected_count=-1)

    def test_zero_scale(self) -> None:
        """Track rejects zero scale."""
        with pytest.raises(ValueError, match="scale must be positive"):
            self._make_track(scale=0.0)

    def test_keypoint_conf_mismatch(self) -> None:
        """Track rejects mismatched keypoint_conf length."""
        with pytest.raises(ValueError, match="keypoint_conf length"):
            Track(
                track_id=0,
                keypoints=np.random.rand(4, 2),
                keypoint_conf=np.random.rand(3),
                state=TrackState.TENTATIVE,
                det_confidence=None,
                scale=1.0,
                velocities=np.random.rand(4, 2),
                age=0,
                hit_streak=0,
                detected_count=0,
            )


class TestValidateSigmas:
    """Tests for the validate_sigmas function."""

    def test_valid_sigmas(self) -> None:
        """Valid sigmas array is returned unchanged."""
        sigmas = np.array([0.08, 0.06, 0.04])
        result = validate_sigmas(sigmas, n_keypoints=3)
        np.testing.assert_array_equal(result, sigmas)

    def test_none_returns_default(self) -> None:
        """None sigmas returns uniform default array."""
        result = validate_sigmas(None, n_keypoints=6)
        expected = np.full(6, DEFAULT_SIGMA_VALUE)
        np.testing.assert_array_equal(result, expected)

    def test_default_sigma_value(self) -> None:
        """Default sigma value is 0.05."""
        assert DEFAULT_SIGMA_VALUE == 0.05

    def test_wrong_length(self) -> None:
        """Sigmas with wrong length raises ValueError."""
        with pytest.raises(ValueError, match="must match"):
            validate_sigmas(np.array([0.1, 0.2]), n_keypoints=3)

    def test_negative_sigma(self) -> None:
        """Negative sigma values raise ValueError."""
        with pytest.raises(ValueError, match="positive"):
            validate_sigmas(np.array([0.1, -0.05, 0.1]), n_keypoints=3)

    def test_zero_sigma(self) -> None:
        """Zero sigma values raise ValueError."""
        with pytest.raises(ValueError, match="positive"):
            validate_sigmas(np.array([0.1, 0.0, 0.1]), n_keypoints=3)

    def test_single_keypoint(self) -> None:
        """Sigmas validation works for K=1."""
        result = validate_sigmas(np.array([0.1]), n_keypoints=1)
        np.testing.assert_array_equal(result, np.array([0.1]))

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_default_for_various_k(self, k: int) -> None:
        """Default sigmas work for various K values."""
        result = validate_sigmas(None, n_keypoints=k)
        assert result.shape == (k,)
        np.testing.assert_array_equal(result, np.full(k, 0.05))
