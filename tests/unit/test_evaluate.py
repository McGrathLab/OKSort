"""Unit tests for benchmarks.evaluate — TrackEval integration."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmarks.evaluate import (
    BenchmarkResults,
    CameraMetrics,
    TrackerMetrics,
    prepare_mot_directory,
    write_tracker_results,
)
from benchmarks.runners import TrackerResult


def _create_mock_h5(path: Path) -> None:
    """Create a minimal mock HDF5 for evaluate tests."""
    n_kpts = 6
    frames = np.array([1, 1, 2, 2], dtype=np.int32)
    gt_ids = np.array([0, 1, 0, 1], dtype=np.int32)
    keypoints = np.random.rand(4, n_kpts, 2).astype(np.float32) * 100
    keypoint_conf = np.full((4, n_kpts), 0.9, dtype=np.float32)
    det_confidence = np.full(4, 0.95, dtype=np.float32)
    obb_points = np.zeros((4, 4, 2), dtype=np.float32)
    for i in range(4):
        cx, cy = keypoints[i, 0]
        obb_points[i] = [
            [cx - 5, cy - 5],
            [cx + 5, cy - 5],
            [cx + 5, cy + 5],
            [cx - 5, cy + 5],
        ]
    obb_angle = np.zeros(4, dtype=np.float32)

    with h5py.File(path, "w") as f:
        g = f.create_group("test_cam")
        g.create_dataset("frame", data=frames)
        g.create_dataset("gt_fish_id", data=gt_ids)
        g.create_dataset("keypoints", data=keypoints)
        g.create_dataset("keypoint_conf", data=keypoint_conf)
        g.create_dataset("det_confidence", data=det_confidence)
        g.create_dataset("obb_points", data=obb_points)
        g.create_dataset("obb_angle", data=obb_angle)


class TestPrepareMOTDirectory:
    """Tests for MOTChallenge directory structure creation."""

    def test_creates_gt_directory(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        benchmark_root, frame_maps = prepare_mot_directory(
            tmp_path / "output", h5_path, ["test_cam"]
        )

        gt_dir = benchmark_root / "gt" / "mot_challenge" / "test_cam-train" / "gt"
        assert gt_dir.exists()
        assert (gt_dir / "gt.txt").exists()

    def test_creates_seqinfo(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        benchmark_root, _ = prepare_mot_directory(
            tmp_path / "output", h5_path, ["test_cam"]
        )

        seqinfo = (
            benchmark_root / "gt" / "mot_challenge" / "test_cam-train" / "seqinfo.ini"
        )
        assert seqinfo.exists()

    def test_returns_frame_maps(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        _, frame_maps = prepare_mot_directory(
            tmp_path / "output", h5_path, ["test_cam"]
        )

        assert "test_cam" in frame_maps
        assert len(frame_maps["test_cam"]) == 2  # 2 unique frames


class TestWriteTrackerResults:
    """Tests for tracker output file writing."""

    def test_creates_tracker_files(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        benchmark_root, frame_maps = prepare_mot_directory(
            tmp_path / "output", h5_path, ["test_cam"]
        )

        tracker_result = TrackerResult(
            tracker_name="OKSort",
            per_frame_results={
                1: [(1, np.array([10, 20, 30, 40]))],
                2: [(1, np.array([11, 21, 31, 41]))],
            },
            elapsed_seconds=0.5,
        )

        write_tracker_results(
            benchmark_root,
            "OKSort",
            ["test_cam"],
            {"test_cam": tracker_result},
            frame_maps,
        )

        tracker_file = (
            benchmark_root
            / "trackers"
            / "mot_challenge"
            / "test_cam-train"
            / "OKSort"
            / "data"
            / "test_cam.txt"
        )
        assert tracker_file.exists()
        lines = tracker_file.read_text().strip().split("\n")
        assert len(lines) == 2


class TestBenchmarkResultsDataclass:
    """Tests for BenchmarkResults structure."""

    def test_construction(self) -> None:
        cam_metrics = CameraMetrics(
            camera="cam_a", metrics={"HOTA": 0.5, "MOTA": 0.6, "IDF1": 0.7}
        )
        tracker_metrics = TrackerMetrics(
            tracker_name="OKSort",
            per_camera=[cam_metrics],
            aggregated={"HOTA": 0.5, "MOTA": 0.6, "IDF1": 0.7},
            elapsed_seconds=1.0,
        )
        results = BenchmarkResults(
            trackers=[tracker_metrics], cameras=["cam_a"]
        )
        assert len(results.trackers) == 1
        assert results.trackers[0].tracker_name == "OKSort"
        assert results.trackers[0].aggregated["HOTA"] == 0.5
