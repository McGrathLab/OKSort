"""Tests for Detection dataclass and sigma validation."""

import numpy as np
import pytest

from oksort import DEFAULT_SIGMA_VALUE, Detection, validate_sigmas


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
