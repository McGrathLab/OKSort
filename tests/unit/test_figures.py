"""Unit tests for benchmarks.figures — figure generation and CSV export."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")

from benchmarks.evaluate import BenchmarkResults, CameraMetrics, TrackerMetrics
from benchmarks.figures import (
    _apply_style,
    plot_metrics_bar,
    plot_timing_bar,
    save_figure_with_csv,
)


class TestSaveFigureWithCsv:
    """Tests for save_figure_with_csv."""

    def test_creates_png_and_csv(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [4, 5, 6])
        data = {"x": ["1", "2", "3"], "y": ["4", "5", "6"]}
        png_path = tmp_path / "test.png"

        fig_path, csv_path = save_figure_with_csv(fig, data, png_path)

        assert fig_path.exists()
        assert csv_path.exists()
        assert fig_path.suffix == ".png"
        assert csv_path.suffix == ".csv"

    def test_csv_content_matches_data(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([1, 2], [3, 4])
        data = {"col_a": ["val1", "val2"], "col_b": ["val3", "val4"]}
        png_path = tmp_path / "test.png"

        _, csv_path = save_figure_with_csv(fig, data, png_path)
        content = csv_path.read_text().strip().split("\n")

        assert content[0] == "col_a,col_b"
        assert content[1] == "val1,val3"
        assert content[2] == "val2,val4"

    def test_custom_csv_path(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        custom_csv = tmp_path / "custom.csv"
        png_path = tmp_path / "test.png"

        _, csv_path = save_figure_with_csv(
            fig, {"a": ["1"]}, png_path, csv_path=custom_csv
        )
        assert csv_path == custom_csv
        assert csv_path.exists()

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([1], [1])
        deep_path = tmp_path / "a" / "b" / "c" / "test.png"

        fig_path, _ = save_figure_with_csv(fig, {"x": ["1"]}, deep_path)
        assert fig_path.exists()


def _make_benchmark_results() -> BenchmarkResults:
    """Create mock BenchmarkResults for testing."""
    return BenchmarkResults(
        trackers=[
            TrackerMetrics(
                tracker_name="OKSort",
                per_camera=[
                    CameraMetrics("cam_a", {"HOTA": 0.65, "MOTA": 0.70, "IDF1": 0.72})
                ],
                aggregated={"HOTA": 0.65, "MOTA": 0.70, "IDF1": 0.72},
                elapsed_seconds=1.5,
            ),
            TrackerMetrics(
                tracker_name="ByteTrack",
                per_camera=[
                    CameraMetrics("cam_a", {"HOTA": 0.50, "MOTA": 0.55, "IDF1": 0.58})
                ],
                aggregated={"HOTA": 0.50, "MOTA": 0.55, "IDF1": 0.58},
                elapsed_seconds=2.0,
            ),
        ],
        cameras=["cam_a"],
    )


class TestPlotMetricsBar:
    """Tests for plot_metrics_bar."""

    def test_creates_figure_and_csv(self, tmp_path: Path) -> None:
        results = _make_benchmark_results()
        fig_path, csv_path = plot_metrics_bar(results, tmp_path)

        assert fig_path.exists()
        assert csv_path.exists()
        assert fig_path.name == "metrics_comparison.png"

    def test_csv_has_correct_columns(self, tmp_path: Path) -> None:
        results = _make_benchmark_results()
        _, csv_path = plot_metrics_bar(results, tmp_path)

        header = csv_path.read_text().split("\n")[0]
        assert "tracker" in header
        assert "HOTA" in header
        assert "MOTA" in header
        assert "IDF1" in header


class TestPlotTimingBar:
    """Tests for plot_timing_bar."""

    def test_creates_figure_and_csv(self, tmp_path: Path) -> None:
        results = _make_benchmark_results()
        fig_path, csv_path = plot_timing_bar(results, tmp_path)

        assert fig_path.exists()
        assert csv_path.exists()
        assert fig_path.name == "timing_comparison.png"

    def test_csv_has_timing_data(self, tmp_path: Path) -> None:
        results = _make_benchmark_results()
        _, csv_path = plot_timing_bar(results, tmp_path)

        lines = csv_path.read_text().strip().split("\n")
        assert len(lines) == 3  # Header + 2 trackers
        assert "elapsed_seconds" in lines[0]


class TestApplyStyle:
    """Tests for _apply_style."""

    def test_sets_expected_params(self) -> None:
        _apply_style()
        assert plt.rcParams["figure.facecolor"] == "white"
        assert plt.rcParams["axes.spines.top"] is False
        assert plt.rcParams["axes.spines.right"] is False
