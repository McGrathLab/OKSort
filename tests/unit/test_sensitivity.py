"""Unit tests for benchmarks.sensitivity — sigma sensitivity analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from benchmarks.sensitivity import (
    AQUAPOSE_KEYPOINT_NAMES,
    AQUAPOSE_SIGMAS,
    SensitivityResults,
    build_sigma_configs,
    plot_sensitivity,
)


class TestBuildSigmaConfigs:
    """Tests for build_sigma_configs."""

    def test_returns_correct_number_of_configs(self) -> None:
        configs = build_sigma_configs()
        # 2 baselines + 6 leave-outs
        assert len(configs) == 8

    def test_uniform_config(self) -> None:
        configs = build_sigma_configs()
        np.testing.assert_array_equal(configs["uniform"], np.full(6, 0.05))

    def test_tuned_config(self) -> None:
        configs = build_sigma_configs()
        np.testing.assert_array_equal(configs["tuned"], AQUAPOSE_SIGMAS)

    def test_leave_out_configs_have_one_high_sigma(self) -> None:
        configs = build_sigma_configs()
        for i, name in enumerate(AQUAPOSE_KEYPOINT_NAMES):
            key = f"leave_out_{name}"
            assert key in configs
            sigmas = configs[key]
            assert sigmas[i] == 1.0  # The left-out keypoint

    def test_leave_out_preserves_other_sigmas(self) -> None:
        configs = build_sigma_configs()
        for i, name in enumerate(AQUAPOSE_KEYPOINT_NAMES):
            key = f"leave_out_{name}"
            sigmas = configs[key]
            for j in range(6):
                if j != i:
                    assert sigmas[j] == pytest.approx(AQUAPOSE_SIGMAS[j])

    def test_custom_baseline(self) -> None:
        custom = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        configs = build_sigma_configs(baseline_sigmas=custom)
        np.testing.assert_array_equal(configs["tuned"], custom)

    def test_custom_leave_out_value(self) -> None:
        configs = build_sigma_configs(leave_out_value=5.0)
        for name in AQUAPOSE_KEYPOINT_NAMES:
            key = f"leave_out_{name}"
            assert 5.0 in configs[key]

    def test_custom_n_keypoints(self) -> None:
        baseline = np.array([0.05, 0.05, 0.05, 0.05])
        configs = build_sigma_configs(
            baseline_sigmas=baseline, n_keypoints=4
        )
        assert len(configs) == 6  # 2 baselines + 4 leave-outs
        assert "leave_out_kp_0" in configs  # Falls back to generic names


class TestPlotSensitivity:
    """Tests for plot_sensitivity."""

    def test_creates_figure_and_csv(self, tmp_path: Path) -> None:
        results = SensitivityResults(
            configs={
                "uniform": np.full(6, 0.05),
                "tuned": AQUAPOSE_SIGMAS.copy(),
                "leave_out_snout": np.array([1.0, 0.06, 0.04, 0.04, 0.05, 0.07]),
            },
            hota_scores={
                "uniform": 0.45,
                "tuned": 0.55,
                "leave_out_snout": 0.48,
            },
        )

        fig_path, csv_path = plot_sensitivity(results, tmp_path)
        assert fig_path.exists()
        assert csv_path.exists()
        assert fig_path.name == "sigma_sensitivity.png"

    def test_csv_has_sigma_columns(self, tmp_path: Path) -> None:
        results = SensitivityResults(
            configs={
                "uniform": np.full(6, 0.05),
                "tuned": AQUAPOSE_SIGMAS.copy(),
            },
            hota_scores={"uniform": 0.45, "tuned": 0.55},
        )

        _, csv_path = plot_sensitivity(results, tmp_path)
        header = csv_path.read_text().split("\n")[0]
        assert "config_name" in header
        assert "hota" in header
        assert "sigma_0" in header
        assert "sigma_5" in header
