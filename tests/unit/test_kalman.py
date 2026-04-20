"""Tests for KeypointKalmanFilter."""

import numpy as np
import numpy.testing as npt
import pytest

from oksort import KeypointKalmanFilter


class TestKalmanFilterConstruction:
    """Tests for KF initialization."""

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_state_dimension(self, k: int) -> None:
        """State dimension is 4K for K keypoints."""
        kf = KeypointKalmanFilter(n_keypoints=k)
        state = kf.get_state()
        assert state["mean"].shape == (4 * k,)
        assert state["covariance"].shape == (4 * k, 4 * k)
        assert state["n_keypoints"] == k

    def test_default_base_r(self) -> None:
        """Default base_r is 10.0 (matches AquaPose source)."""
        kf = KeypointKalmanFilter(n_keypoints=4)
        assert kf._base_r == 10.0

    def test_custom_base_r(self) -> None:
        """Custom base_r is stored."""
        kf = KeypointKalmanFilter(n_keypoints=4, base_r=0.5)
        assert kf._base_r == 0.5


class TestKalmanFilterInitiate:
    """Tests for KF initiation from first observation."""

    def test_initiate_sets_positions(self) -> None:
        """Initiate sets positions to measured values."""
        kf = KeypointKalmanFilter(n_keypoints=3)
        kps = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        conf = np.array([0.9, 0.8, 0.7])
        kf.initiate(kps, conf)
        npt.assert_allclose(kf.predicted_keypoints, kps)

    def test_initiate_sets_velocities_zero(self) -> None:
        """Initiate sets velocities to zero."""
        kf = KeypointKalmanFilter(n_keypoints=3)
        kps = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        conf = np.array([0.9, 0.8, 0.7])
        kf.initiate(kps, conf)
        npt.assert_allclose(kf.predicted_velocities, np.zeros((3, 2)))


class TestKalmanFilterPredict:
    """Tests for KF prediction step."""

    def test_predict_applies_velocity(self) -> None:
        """Predict moves positions by velocity (dt=1)."""
        kf = KeypointKalmanFilter(n_keypoints=2)
        # Manually set state: keypoint 0 at (1,2) with velocity (0.5, -0.3)
        kf._mean = np.array([1.0, 2.0, 0.5, -0.3, 10.0, 20.0, 1.0, 2.0])
        kf.predict()
        expected_kps = np.array([[1.5, 1.7], [11.0, 22.0]])
        npt.assert_allclose(kf.predicted_keypoints, expected_kps, atol=1e-10)

    def test_predict_preserves_velocities(self) -> None:
        """Predict preserves velocities under constant-velocity model."""
        kf = KeypointKalmanFilter(n_keypoints=2)
        kf._mean = np.array([1.0, 2.0, 0.5, -0.3, 10.0, 20.0, 1.0, 2.0])
        kf.predict()
        expected_vel = np.array([[0.5, -0.3], [1.0, 2.0]])
        npt.assert_allclose(kf.predicted_velocities, expected_vel, atol=1e-10)

    def test_covariance_grows_after_predict(self) -> None:
        """Covariance increases after prediction (process noise added)."""
        kf = KeypointKalmanFilter(n_keypoints=2)
        kf.initiate(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0.9, 0.9]))
        cov_before = kf._covariance.copy()
        kf.predict()
        # Trace should increase due to process noise
        assert np.trace(kf._covariance) > np.trace(cov_before)


class TestKalmanFilterUpdate:
    """Tests for KF update step."""

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_predict_update_roundtrip_identity_noise(self, k: int) -> None:
        """Predict then update with same measurement is near-lossless.

        With zero process noise and identity-like measurement noise,
        update should return state close to the measurement.
        """
        kf = KeypointKalmanFilter(
            n_keypoints=k,
            base_r=1.0,
            process_noise_position=0.0,
            process_noise_velocity=0.0,
        )
        # Initialize with known positions
        kps = np.random.rand(k, 2) * 10
        conf = np.ones(k)
        kf.initiate(kps, conf)

        # Predict (no process noise, so state should be same)
        kf.predict()

        # Update with same measurement
        kf.update(kps, conf)

        # Positions should be very close to original
        npt.assert_allclose(kf.predicted_keypoints, kps, atol=1e-6)

    def test_high_confidence_low_noise(self) -> None:
        """High confidence produces low measurement noise (R close to base_r)."""
        kf = KeypointKalmanFilter(n_keypoints=2, base_r=1.0)
        kf.initiate(np.array([[0.0, 0.0], [1.0, 1.0]]), np.ones(2))
        kf.predict()

        # Update with high confidence — should trust measurement
        measurement = np.array([[5.0, 5.0], [6.0, 6.0]])
        kf.update(measurement, np.array([1.0, 1.0]))

        # Should be close to measurement (high confidence = low noise)
        diff = np.abs(kf.predicted_keypoints - measurement)
        assert np.all(diff < 3.0)  # Reasonable closeness

    def test_low_confidence_high_noise(self) -> None:
        """Low confidence produces high measurement noise, trusting prior more."""
        kf = KeypointKalmanFilter(n_keypoints=2, base_r=10.0)
        prior_kps = np.array([[0.0, 0.0], [1.0, 1.0]])
        kf.initiate(prior_kps, np.ones(2))
        # Run several predict/update cycles with high-conf to tighten covariance
        for _ in range(10):
            kf.predict()
            kf.update(prior_kps, np.ones(2))
        kf.predict()

        # Update with very low confidence — should trust prior more
        measurement = np.array([[100.0, 100.0], [100.0, 100.0]])
        kf.update(measurement, np.array([0.001, 0.001]))

        # Should be closer to prior than to measurement
        dist_to_prior = np.linalg.norm(kf.predicted_keypoints - prior_kps)
        dist_to_meas = np.linalg.norm(kf.predicted_keypoints - measurement)
        assert dist_to_prior < dist_to_meas

    def test_confidence_clamping(self) -> None:
        """Very low confidence is clamped to prevent infinite R."""
        kf = KeypointKalmanFilter(n_keypoints=2, base_r=1.0)
        kf.initiate(np.array([[0.0, 0.0], [1.0, 1.0]]), np.ones(2))
        kf.predict()
        # Should not raise with near-zero confidence
        kf.update(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0.0, 0.0]))

    def test_r_scales_inversely_with_confidence(self) -> None:
        """R diagonal entries are base_r / conf for each keypoint."""
        kf = KeypointKalmanFilter(n_keypoints=2, base_r=2.0)
        kf.initiate(np.zeros((2, 2)), np.ones(2))

        # Two updates with different confidences should produce different results
        kf_high = KeypointKalmanFilter(
            n_keypoints=2,
            base_r=2.0,
            process_noise_position=0.0,
            process_noise_velocity=0.0,
        )
        kf_low = KeypointKalmanFilter(
            n_keypoints=2,
            base_r=2.0,
            process_noise_position=0.0,
            process_noise_velocity=0.0,
        )

        init_kps = np.zeros((2, 2))
        kf_high.initiate(init_kps, np.ones(2))
        kf_low.initiate(init_kps, np.ones(2))

        kf_high.predict()
        kf_low.predict()

        meas = np.array([[10.0, 10.0], [10.0, 10.0]])
        kf_high.update(meas, np.array([1.0, 1.0]))  # R = 2.0
        kf_low.update(meas, np.array([0.1, 0.1]))  # R = 20.0

        # High confidence should be closer to measurement
        dist_high = np.linalg.norm(kf_high.predicted_keypoints - meas)
        dist_low = np.linalg.norm(kf_low.predicted_keypoints - meas)
        assert dist_high < dist_low


class TestKalmanFilterProperties:
    """Tests for predicted_keypoints and predicted_velocities properties."""

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_predicted_keypoints_shape(self, k: int) -> None:
        """predicted_keypoints returns (K, 2)."""
        kf = KeypointKalmanFilter(n_keypoints=k)
        assert kf.predicted_keypoints.shape == (k, 2)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_predicted_velocities_shape(self, k: int) -> None:
        """predicted_velocities returns (K, 2)."""
        kf = KeypointKalmanFilter(n_keypoints=k)
        assert kf.predicted_velocities.shape == (k, 2)


class TestKalmanFilterSerialization:
    """Tests for state get/set serialization."""

    def test_get_state_keys(self) -> None:
        """get_state returns dict with expected keys."""
        kf = KeypointKalmanFilter(n_keypoints=4)
        state = kf.get_state()
        assert set(state.keys()) == {"mean", "covariance", "n_keypoints"}

    def test_get_state_returns_copies(self) -> None:
        """get_state returns copies, not references."""
        kf = KeypointKalmanFilter(n_keypoints=4)
        state = kf.get_state()
        state["mean"][0] = 999.0
        assert kf._mean[0] != 999.0

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_roundtrip_serialization(self, k: int) -> None:
        """from_state(get_state()) produces identical predictions."""
        kf = KeypointKalmanFilter(n_keypoints=k, base_r=0.5)
        kps = np.random.rand(k, 2) * 10
        conf = np.random.rand(k) * 0.5 + 0.5
        kf.initiate(kps, conf)
        kf.predict()

        state = kf.get_state()
        kf_restored = KeypointKalmanFilter.from_state(state, base_r=0.5)

        npt.assert_array_equal(kf_restored._mean, kf._mean)
        npt.assert_array_equal(kf_restored._covariance, kf._covariance)
        npt.assert_array_equal(kf_restored.predicted_keypoints, kf.predicted_keypoints)
        npt.assert_array_equal(
            kf_restored.predicted_velocities, kf.predicted_velocities
        )

    def test_from_state_independent(self) -> None:
        """Restored filter is independent of original state dict."""
        kf = KeypointKalmanFilter(n_keypoints=4)
        kf.initiate(np.random.rand(4, 2), np.ones(4))
        state = kf.get_state()
        kf_restored = KeypointKalmanFilter.from_state(state)

        # Mutate original state dict
        state["mean"][0] = 999.0

        # Restored should be unaffected
        assert kf_restored._mean[0] != 999.0
