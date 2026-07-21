"""Unit tests for benchmarks.runners — tracker execution adapters."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from benchmarks.runners import TrackerResult, _obb_area, _track_to_bbox, run_oksort


class _FakeBboxLoader:
    """In-memory fake loader module exposing iter_frames() with a bbox key.

    Mirrors the PoseTrack21/3D-POP detection-dict contract (K=4 for this
    test): keypoints, keypoint_conf, bbox (axis-aligned xyxy), det_confidence,
    gt_track_id -- no obb_points/obb_angle keys at all.
    """

    @staticmethod
    def iter_frames(source, seq_name):
        del source, seq_name
        for frame_num in (1, 2):
            dets = [
                {
                    "keypoints": np.array(
                        [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]
                    ),
                    "keypoint_conf": np.array([1.0, 1.0, 1.0, 1.0]),
                    "bbox": np.array([10.0, 10.0, 20.0, 20.0]),
                    "det_confidence": 1.0,
                    "gt_track_id": 0,
                }
            ]
            yield frame_num, dets


def _create_mock_h5(path: Path) -> None:
    """Create a minimal mock HDF5 for runner tests."""
    n_kpts = 6
    n_dets = 6
    # 3 frames, 2 detections each
    frames = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    gt_ids = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    keypoints = np.random.rand(n_dets, n_kpts, 2).astype(np.float32) * 100
    keypoint_conf = np.full((n_dets, n_kpts), 0.9, dtype=np.float32)
    det_confidence = np.full(n_dets, 0.95, dtype=np.float32)
    # Simple axis-aligned OBBs (10x10 squares)
    obb_points = np.zeros((n_dets, 4, 2), dtype=np.float32)
    for i in range(n_dets):
        cx, cy = keypoints[i, 0]  # Use first keypoint as center
        obb_points[i] = [
            [cx - 5, cy - 5],
            [cx + 5, cy - 5],
            [cx + 5, cy + 5],
            [cx - 5, cy + 5],
        ]
    obb_angle = np.zeros(n_dets, dtype=np.float32)

    with h5py.File(path, "w") as f:
        g = f.create_group("test_cam")
        g.create_dataset("frame", data=frames)
        g.create_dataset("gt_fish_id", data=gt_ids)
        g.create_dataset("keypoints", data=keypoints)
        g.create_dataset("keypoint_conf", data=keypoint_conf)
        g.create_dataset("det_confidence", data=det_confidence)
        g.create_dataset("obb_points", data=obb_points)
        g.create_dataset("obb_angle", data=obb_angle)


class TestObbArea:
    """Tests for _obb_area shoelace formula."""

    def test_rectangle_10x20(self) -> None:
        obb = np.array([[0, 0], [10, 0], [10, 20], [0, 20]], dtype=np.float32)
        area = _obb_area(obb)
        assert area == pytest.approx(200.0)

    def test_unit_square(self) -> None:
        obb = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        area = _obb_area(obb)
        assert area == pytest.approx(1.0)

    def test_rotated_square(self) -> None:
        """45-degree rotated unit square centered at origin."""
        d = np.sqrt(2) / 2
        obb = np.array([[0, -d], [d, 0], [0, d], [-d, 0]], dtype=np.float32)
        area = _obb_area(obb)
        assert area == pytest.approx(1.0, rel=1e-3)


class TestTrackToBbox:
    """Tests for _track_to_bbox."""

    def test_simple_keypoints(self) -> None:
        kpts = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32)
        bbox = _track_to_bbox(kpts)
        np.testing.assert_array_almost_equal(bbox, [10, 20, 50, 60])

    def test_single_keypoint(self) -> None:
        kpts = np.array([[25, 35]], dtype=np.float32)
        bbox = _track_to_bbox(kpts)
        np.testing.assert_array_almost_equal(bbox, [25, 35, 25, 35])


class TestRunOksort:
    """Tests for run_oksort."""

    def test_returns_tracker_result(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)
        result = run_oksort(h5_path, "test_cam", det_thresh=0.1, n_init=1)
        assert isinstance(result, TrackerResult)
        assert result.tracker_name == "OKSort"
        assert result.elapsed_seconds > 0

    def test_has_per_frame_results(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)
        result = run_oksort(h5_path, "test_cam", det_thresh=0.1, n_init=1)
        assert len(result.per_frame_results) == 3  # 3 frames

    def test_track_ids_are_nonnegative(self, tmp_path: Path) -> None:
        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)
        result = run_oksort(h5_path, "test_cam", det_thresh=0.1, n_init=1)
        for _frame_num, tracks in result.per_frame_results.items():
            for track_id, bbox in tracks:
                assert track_id >= 0
                assert bbox.shape == (4,)


class TestRunOksortBboxPath:
    """Tests for run_oksort's bbox-native path (arbitrary K, no OBB keys)."""

    def test_accepts_loader_module_and_n_keypoints(self) -> None:
        result = run_oksort(
            "unused_source",
            "unused_seq",
            loader_module=_FakeBboxLoader,
            n_keypoints=4,
            det_thresh=0.1,
            n_init=1,
        )
        assert isinstance(result, TrackerResult)
        assert len(result.per_frame_results) == 2

    def test_per_frame_results_contain_xyxy_bboxes(self) -> None:
        result = run_oksort(
            "unused_source",
            "unused_seq",
            loader_module=_FakeBboxLoader,
            n_keypoints=4,
            det_thresh=0.1,
            n_init=1,
        )
        for _frame_num, tracks in result.per_frame_results.items():
            for track_id, bbox in tracks:
                assert track_id >= 0
                assert bbox.shape == (4,)

    def test_scale_derived_from_bbox_area_no_obb_required(self) -> None:
        # The fake loader's detections carry no obb_points/obb_angle keys
        # at all -- if the bbox-native path ever touched obb_points, this
        # would raise a KeyError.
        result = run_oksort(
            "unused_source",
            "unused_seq",
            loader_module=_FakeBboxLoader,
            n_keypoints=4,
            det_thresh=0.1,
            n_init=1,
        )
        assert isinstance(result, TrackerResult)


class TestRunBoxmotTracker:
    """Tests for run_boxmot_tracker with mock tracker class."""

    def test_with_mock_tracker(self, tmp_path: Path) -> None:
        from benchmarks.runners import run_boxmot_tracker

        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        # Mock tracker that returns (M, 8) array
        mock_tracker = MagicMock()
        mock_tracker.update.return_value = np.array(
            [[10.0, 20.0, 30.0, 40.0, 1.0, 0.9, 0.0, 0.0]]
        )

        # Mock class that returns the mock instance
        mock_cls = MagicMock(return_value=mock_tracker)

        result = run_boxmot_tracker(
            h5_path, "test_cam", mock_cls, tracker_name="MockTracker"
        )
        assert isinstance(result, TrackerResult)
        assert result.tracker_name == "MockTracker"
        assert result.elapsed_seconds > 0
        assert len(result.per_frame_results) == 3

    def test_mock_tracker_extracts_tracks(self, tmp_path: Path) -> None:
        from benchmarks.runners import run_boxmot_tracker

        h5_path = tmp_path / "test.h5"
        _create_mock_h5(h5_path)

        mock_tracker = MagicMock()
        mock_tracker.update.return_value = np.array(
            [
                [10.0, 20.0, 30.0, 40.0, 1.0, 0.9, 0.0, 0.0],
                [50.0, 60.0, 70.0, 80.0, 2.0, 0.8, 0.0, 0.0],
            ]
        )
        mock_cls = MagicMock(return_value=mock_tracker)

        result = run_boxmot_tracker(h5_path, "test_cam", mock_cls, tracker_name="Mock")

        # Each frame should have 2 tracks
        for _frame_num, tracks in result.per_frame_results.items():
            assert len(tracks) == 2
            assert tracks[0][0] == 1  # track_id
            assert tracks[1][0] == 2
