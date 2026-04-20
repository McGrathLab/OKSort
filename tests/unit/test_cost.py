"""Tests for OKS, OCM, combined cost, and gating functions."""

import numpy as np
import numpy.testing as npt
import pytest

from oksort import (
    combined_cost_matrix,
    gate_cost_matrix,
    ocm_cost_matrix,
    oks_cost_matrix,
)


class TestOksCostMatrix:
    """Tests for the OKS cost matrix function."""

    def _make_inputs(
        self, n: int, m: int, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create synthetic inputs for oks_cost_matrix."""
        pred_kps = np.random.rand(n, k, 2) * 10
        det_kps = np.random.rand(m, k, 2) * 10
        det_conf = np.random.rand(m, k) * 0.5 + 0.5  # [0.5, 1.0]
        scales = np.ones(m) * 2.0
        sigmas = np.full(k, 0.05)
        return pred_kps, det_kps, det_conf, scales, sigmas

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_identical_keypoints_perfect_similarity(self, k: int) -> None:
        """Identical predicted and detected keypoints produce OKS = 1.0 on diagonal."""
        kps = np.random.rand(3, k, 2) * 10
        conf = np.ones((3, k))
        scales = np.ones(3) * 2.0
        sigmas = np.full(k, 0.05)
        oks = oks_cost_matrix(kps, kps, conf, scales, sigmas)
        # Diagonal entries (track i vs detection i) should be 1.0
        npt.assert_allclose(np.diag(oks), np.ones(3), atol=1e-10)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_single_pair_identical(self, k: int) -> None:
        """Single track and detection with identical keypoints produce OKS = 1.0."""
        kps = np.random.rand(1, k, 2) * 10
        conf = np.ones((1, k))
        scales = np.ones(1) * 2.0
        sigmas = np.full(k, 0.05)
        oks = oks_cost_matrix(kps, kps, conf, scales, sigmas)
        npt.assert_allclose(oks[0, 0], 1.0, atol=1e-10)

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_distant_keypoints_low_similarity(self, k: int) -> None:
        """Very distant keypoints produce OKS near 0."""
        pred_kps = np.zeros((1, k, 2))
        det_kps = np.ones((1, k, 2)) * 1000.0
        conf = np.ones((1, k))
        scales = np.ones(1) * 1.0
        sigmas = np.full(k, 0.05)
        oks = oks_cost_matrix(pred_kps, det_kps, conf, scales, sigmas)
        assert oks[0, 0] < 0.01

    @pytest.mark.parametrize("k", [4, 6, 17])
    def test_sigma_changes_affect_oks(self, k: int) -> None:
        """Different sigma values produce different OKS scores."""
        pred_kps = np.random.rand(2, k, 2) * 5
        det_kps = pred_kps + np.random.rand(2, k, 2) * 0.5  # Slightly offset
        conf = np.ones((2, k))
        scales = np.ones(2) * 2.0

        oks_small = oks_cost_matrix(pred_kps, det_kps, conf, scales, np.full(k, 0.01))
        oks_large = oks_cost_matrix(pred_kps, det_kps, conf, scales, np.full(k, 0.50))
        # Larger sigmas should produce higher OKS (more tolerant)
        assert np.all(oks_large >= oks_small - 1e-10)
        # And they should actually differ
        assert not np.allclose(oks_small, oks_large)

    def test_output_shape(self) -> None:
        """OKS matrix has shape (N, M)."""
        pred_kps, det_kps, det_conf, scales, sigmas = self._make_inputs(3, 5, 6)
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        assert oks.shape == (3, 5)

    def test_values_in_range(self) -> None:
        """OKS values are in [0, 1]."""
        pred_kps, det_kps, det_conf, scales, sigmas = self._make_inputs(4, 4, 6)
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        assert np.all(oks >= 0.0)
        assert np.all(oks <= 1.0)

    def test_empty_tracks(self) -> None:
        """Zero tracks returns empty (0, M) array."""
        pred_kps = np.empty((0, 6, 2))
        det_kps = np.random.rand(3, 6, 2)
        det_conf = np.ones((3, 6))
        scales = np.ones(3)
        sigmas = np.full(6, 0.05)
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        assert oks.shape == (0, 3)

    def test_empty_detections(self) -> None:
        """Zero detections returns empty (N, 0) array."""
        pred_kps = np.random.rand(3, 6, 2)
        det_kps = np.empty((0, 6, 2))
        det_conf = np.empty((0, 6))
        scales = np.empty(0)
        sigmas = np.full(6, 0.05)
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        assert oks.shape == (3, 0)


class TestOcmCostMatrix:
    """Tests for the OCM cost matrix function."""

    def test_parallel_headings_perfect_similarity(self) -> None:
        """Parallel heading vectors produce OCM = 1.0."""
        # Both tracks and detections have heading pointing right (1, 0)
        pred_kps = np.array([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])  # (1, 3, 2)
        det_kps = np.array([[[5.0, 5.0], [6.0, 5.0], [7.0, 5.0]]])  # (1, 3, 2)
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 2))
        npt.assert_allclose(ocm[0, 0], 1.0, atol=1e-10)

    def test_perpendicular_headings_zero_similarity(self) -> None:
        """Perpendicular heading vectors produce OCM = 0.0."""
        # Track heading right, detection heading up
        pred_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]]])
        det_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [0.0, 2.0]]])
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 2))
        npt.assert_allclose(ocm[0, 0], 0.0, atol=1e-10)

    def test_antiparallel_headings_zero_similarity(self) -> None:
        """Anti-parallel heading vectors produce OCM = 0.0 (clamped)."""
        pred_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]]])  # right
        det_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [-2.0, 0.0]]])  # left
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 2))
        npt.assert_allclose(ocm[0, 0], 0.0, atol=1e-10)

    def test_zero_length_heading_parallel_similarity(self) -> None:
        """Zero-length heading defaults to [1,0] — treated as parallel."""
        pred_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
        det_kps = np.array([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]]])
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 2))
        # Both degenerate pred heading and valid det heading [2,0] align
        # with default [1,0], so OCM = 1.0
        npt.assert_allclose(ocm[0, 0], 1.0, atol=1e-10)

    def test_output_shape(self) -> None:
        """OCM matrix has shape (N, M)."""
        pred_kps = np.random.rand(3, 6, 2)
        det_kps = np.random.rand(5, 6, 2)
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 3))
        assert ocm.shape == (3, 5)

    def test_values_in_range(self) -> None:
        """OCM values are in [0, 1]."""
        pred_kps = np.random.rand(4, 6, 2) * 10
        det_kps = np.random.rand(4, 6, 2) * 10
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 3))
        assert np.all(ocm >= 0.0)
        assert np.all(ocm <= 1.0)

    def test_empty_tracks(self) -> None:
        """Zero tracks returns empty (0, M) array."""
        pred_kps = np.empty((0, 6, 2))
        det_kps = np.random.rand(3, 6, 2)
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 3))
        assert ocm.shape == (0, 3)

    def test_empty_detections(self) -> None:
        """Zero detections returns empty (N, 0) array."""
        pred_kps = np.random.rand(3, 6, 2)
        det_kps = np.empty((0, 6, 2))
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading_indices=(0, 3))
        assert ocm.shape == (3, 0)


class TestCombinedCostMatrix:
    """Tests for the combined cost matrix function."""

    def test_without_ocm(self) -> None:
        """With heading_indices=None, cost = (1 - OKS)."""
        pred_kps = np.random.rand(2, 4, 2) * 5
        det_kps = pred_kps + 0.1
        det_conf = np.ones((2, 4))
        scales = np.ones(2) * 2.0
        sigmas = np.full(4, 0.05)

        cost = combined_cost_matrix(
            pred_kps, det_kps, det_conf, scales, sigmas, heading_indices=None
        )
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        npt.assert_allclose(cost, 1.0 - oks, atol=1e-10)

    def test_with_ocm(self) -> None:
        """With heading_indices, cost = (1-OKS) + lambda_ocm*(1-OCM)."""
        pred_kps = np.random.rand(2, 4, 2) * 5
        det_kps = pred_kps + 0.1
        det_conf = np.ones((2, 4))
        scales = np.ones(2) * 2.0
        sigmas = np.full(4, 0.05)
        heading = (0, 2)
        lam = 0.3

        cost = combined_cost_matrix(
            pred_kps,
            det_kps,
            det_conf,
            scales,
            sigmas,
            heading_indices=heading,
            lambda_ocm=lam,
        )
        oks = oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)
        ocm = ocm_cost_matrix(pred_kps, det_kps, heading)
        expected = (1.0 - oks) + lam * (1.0 - ocm)
        npt.assert_allclose(cost, expected, atol=1e-10)

    def test_lambda_zero_equals_oks_only(self) -> None:
        """With lambda_ocm=0, cost = (1 - OKS) regardless of OCM."""
        pred_kps = np.random.rand(2, 4, 2) * 5
        det_kps = pred_kps + 0.2
        det_conf = np.ones((2, 4))
        scales = np.ones(2) * 2.0
        sigmas = np.full(4, 0.05)

        cost_with_ocm = combined_cost_matrix(
            pred_kps,
            det_kps,
            det_conf,
            scales,
            sigmas,
            heading_indices=(0, 2),
            lambda_ocm=0.0,
        )
        cost_without_ocm = combined_cost_matrix(
            pred_kps,
            det_kps,
            det_conf,
            scales,
            sigmas,
            heading_indices=None,
        )
        npt.assert_allclose(cost_with_ocm, cost_without_ocm, atol=1e-10)


class TestGateCostMatrix:
    """Tests for the gating function."""

    def test_distance_gating(self) -> None:
        """Pairs exceeding distance threshold are set to infinity."""
        cost = np.array([[0.1, 0.2], [0.3, 0.4]])
        distances = np.array([[1.0, 5.0], [3.0, 2.0]])
        gated = gate_cost_matrix(
            cost, distances, distance_threshold=4.0, cost_threshold=10.0
        )

        assert gated[0, 0] == 0.1  # distance 1.0 < 4.0
        assert gated[0, 1] == np.inf  # distance 5.0 > 4.0
        assert gated[1, 0] == 0.3  # distance 3.0 < 4.0
        assert gated[1, 1] == 0.4  # distance 2.0 < 4.0

    def test_cost_gating(self) -> None:
        """Pairs exceeding cost threshold are set to infinity."""
        cost = np.array([[0.1, 0.8], [0.3, 0.9]])
        distances = np.array([[1.0, 1.0], [1.0, 1.0]])
        gated = gate_cost_matrix(
            cost, distances, distance_threshold=10.0, cost_threshold=0.5
        )

        assert gated[0, 0] == 0.1  # cost 0.1 < 0.5
        assert gated[0, 1] == np.inf  # cost 0.8 > 0.5
        assert gated[1, 0] == 0.3  # cost 0.3 < 0.5
        assert gated[1, 1] == np.inf  # cost 0.9 > 0.5

    def test_both_thresholds(self) -> None:
        """Both distance and cost gating are applied independently."""
        cost = np.array([[0.1, 0.8], [0.3, 0.4]])
        distances = np.array([[1.0, 1.0], [5.0, 1.0]])
        gated = gate_cost_matrix(
            cost, distances, distance_threshold=4.0, cost_threshold=0.5
        )

        assert gated[0, 0] == 0.1  # both OK
        assert gated[0, 1] == np.inf  # cost exceeded
        assert gated[1, 0] == np.inf  # distance exceeded
        assert gated[1, 1] == 0.4  # both OK

    def test_does_not_modify_original(self) -> None:
        """Gating returns a copy, not modified original."""
        cost = np.array([[0.1, 0.2]])
        distances = np.array([[1.0, 100.0]])
        gated = gate_cost_matrix(
            cost, distances, distance_threshold=5.0, cost_threshold=10.0
        )
        assert cost[0, 1] == 0.2  # Original unchanged
        assert gated[0, 1] == np.inf  # Gated changed

    def test_empty_inputs(self) -> None:
        """Empty cost matrix returns empty gated matrix."""
        cost = np.empty((0, 3))
        distances = np.empty((0, 3))
        gated = gate_cost_matrix(
            cost, distances, distance_threshold=5.0, cost_threshold=10.0
        )
        assert gated.shape == (0, 3)
