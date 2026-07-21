"""Unit tests for benchmarks.adapters — OBB conversion and MOTChallenge format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.adapters import (
    obb_to_bbox,
    obb_to_bbox_batch,
    write_mot_gt,
    write_mot_gt_bbox,
    write_mot_tracker,
    write_seqinfo,
)


class TestObbToBbox:
    """Tests for OBB to axis-aligned bbox conversion."""

    def test_axis_aligned_rectangle(self) -> None:
        """Axis-aligned OBB should produce exact bbox."""
        obb = np.array([[10, 20], [50, 20], [50, 60], [10, 60]], dtype=np.float32)
        x1, y1, x2, y2 = obb_to_bbox(obb)
        assert x1 == pytest.approx(10.0)
        assert y1 == pytest.approx(20.0)
        assert x2 == pytest.approx(50.0)
        assert y2 == pytest.approx(60.0)

    def test_rotated_rectangle(self) -> None:
        """Rotated OBB should produce enclosing axis-aligned bbox."""
        # 45-degree rotated square centered at (50, 50) with half-diagonal 10
        obb = np.array(
            [[50, 50 - 10], [50 + 10, 50], [50, 50 + 10], [50 - 10, 50]],
            dtype=np.float32,
        )
        x1, y1, x2, y2 = obb_to_bbox(obb)
        assert x1 == pytest.approx(40.0)
        assert y1 == pytest.approx(40.0)
        assert x2 == pytest.approx(60.0)
        assert y2 == pytest.approx(60.0)


class TestObbToBboxBatch:
    """Tests for batched OBB to bbox conversion."""

    def test_batch_of_two(self) -> None:
        obbs = np.array(
            [
                [[0, 0], [10, 0], [10, 5], [0, 5]],
                [[20, 30], [40, 30], [40, 50], [20, 50]],
            ],
            dtype=np.float32,
        )
        result = obb_to_bbox_batch(obbs)
        assert result.shape == (2, 4)
        np.testing.assert_array_almost_equal(result[0], [0, 0, 10, 5])
        np.testing.assert_array_almost_equal(result[1], [20, 30, 40, 50])

    def test_single_item_batch(self) -> None:
        obbs = np.array([[[5, 10], [15, 10], [15, 20], [5, 20]]], dtype=np.float32)
        result = obb_to_bbox_batch(obbs)
        assert result.shape == (1, 4)
        np.testing.assert_array_almost_equal(result[0], [5, 10, 15, 20])


def _make_frames_iter(detections_by_frame):
    """Helper to create a frames iterator from a dict."""
    for frame_num in sorted(detections_by_frame.keys()):
        yield frame_num, detections_by_frame[frame_num]


class TestWriteMotGt:
    """Tests for MOTChallenge GT file writer."""

    def test_basic_output(self, tmp_path: Path) -> None:
        frame_map = {10: 1, 20: 2}
        dets = {
            10: [
                {
                    "gt_fish_id": 3,
                    "obb_points": np.array(
                        [[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float32
                    ),
                },
                {
                    "gt_fish_id": 5,
                    "obb_points": np.array(
                        [[20, 20], [30, 20], [30, 30], [20, 30]], dtype=np.float32
                    ),
                },
            ],
            20: [
                {
                    "gt_fish_id": 3,
                    "obb_points": np.array(
                        [[1, 1], [11, 1], [11, 6], [1, 6]], dtype=np.float32
                    ),
                },
            ],
        }
        gt_path = write_mot_gt(tmp_path, "cam_a", _make_frames_iter(dets), frame_map)
        assert gt_path.exists()
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) == 3
        # Check format: frame,id,x,y,w,h,1,1,1.0
        parts = lines[0].split(",")
        assert parts[0] == "1"  # Remapped frame
        assert parts[1] == "1"  # Remapped GT ID (3 -> 1)
        assert parts[6] == "1"
        assert parts[7] == "1"
        assert parts[8] == "1.0"

    def test_excludes_false_positives(self, tmp_path: Path) -> None:
        frame_map = {10: 1}
        dets = {
            10: [
                {
                    "gt_fish_id": -1,
                    "obb_points": np.array(
                        [[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float32
                    ),
                },
                {
                    "gt_fish_id": 1,
                    "obb_points": np.array(
                        [[20, 20], [30, 20], [30, 30], [20, 30]], dtype=np.float32
                    ),
                },
            ],
        }
        gt_path = write_mot_gt(tmp_path, "cam_a", _make_frames_iter(dets), frame_map)
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) == 1  # Only the non-FP detection

    def test_remaps_gt_ids_to_positive(self, tmp_path: Path) -> None:
        frame_map = {10: 1}
        dets = {
            10: [
                {
                    "gt_fish_id": 5,
                    "obb_points": np.array(
                        [[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float32
                    ),
                },
                {
                    "gt_fish_id": 8,
                    "obb_points": np.array(
                        [[20, 20], [30, 20], [30, 30], [20, 30]], dtype=np.float32
                    ),
                },
            ],
        }
        gt_path = write_mot_gt(tmp_path, "cam_a", _make_frames_iter(dets), frame_map)
        lines = gt_path.read_text().strip().split("\n")
        ids = [line.split(",")[1] for line in lines]
        assert ids == ["1", "2"]  # 5->1, 8->2


class TestWriteMotGtBbox:
    """Tests for the bbox-native MOTChallenge GT file writer."""

    def test_basic_output(self, tmp_path: Path) -> None:
        frame_map = {10: 1, 20: 2}
        dets = {
            10: [
                {"gt_track_id": 13, "bbox": np.array([0.0, 0.0, 10.0, 5.0])},
                {"gt_track_id": 14, "bbox": np.array([20.0, 20.0, 30.0, 30.0])},
            ],
            20: [
                {"gt_track_id": 13, "bbox": np.array([1.0, 1.0, 11.0, 6.0])},
            ],
        }
        gt_path = write_mot_gt_bbox(
            tmp_path, "seq_a", _make_frames_iter(dets), frame_map
        )
        assert gt_path.exists()
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) == 3
        parts = lines[0].split(",")
        assert len(parts) == 9  # MOT row format, K-agnostic
        assert parts[0] == "1"
        assert parts[6] == "1"
        assert parts[7] == "1"
        assert parts[8] == "1.0"

    def test_remaps_gt_track_ids_to_positive(self, tmp_path: Path) -> None:
        frame_map = {10: 1}
        dets = {
            10: [
                {"gt_track_id": 13, "bbox": np.array([0.0, 0.0, 10.0, 5.0])},
                {"gt_track_id": 14, "bbox": np.array([20.0, 20.0, 30.0, 30.0])},
            ],
        }
        gt_path = write_mot_gt_bbox(
            tmp_path, "seq_a", _make_frames_iter(dets), frame_map
        )
        lines = gt_path.read_text().strip().split("\n")
        ids = [line.split(",")[1] for line in lines]
        assert ids == ["1", "2"]  # 13->1, 14->2

    def test_skips_non_finite_bbox(self, tmp_path: Path) -> None:
        frame_map = {10: 1}
        dets = {
            10: [
                {
                    "gt_track_id": 13,
                    "bbox": np.array([float("nan"), 0.0, 10.0, 5.0]),
                },
                {"gt_track_id": 14, "bbox": np.array([20.0, 20.0, 30.0, 30.0])},
            ],
        }
        gt_path = write_mot_gt_bbox(
            tmp_path, "seq_a", _make_frames_iter(dets), frame_map
        )
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) == 1


class TestWriteMotTracker:
    """Tests for MOTChallenge tracker output writer."""

    def test_basic_output(self, tmp_path: Path) -> None:
        frame_map = {10: 1, 20: 2}
        results: dict[int, list[tuple[int, np.ndarray]]] = {
            10: [(1, np.array([0.0, 0.0, 10.0, 5.0]))],
            20: [(1, np.array([1.0, 1.0, 11.0, 6.0]))],
        }
        path = write_mot_tracker(tmp_path, "cam_a", "OKSort", results, frame_map)
        assert path.exists()
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        parts = lines[0].split(",")
        assert parts[0] == "1"  # Remapped frame
        assert parts[1] == "1"  # Track ID
        assert parts[-1] == "-1"  # Trailing -1 markers

    def test_skips_unmapped_frames(self, tmp_path: Path) -> None:
        frame_map = {10: 1}
        results: dict[int, list[tuple[int, np.ndarray]]] = {
            10: [(1, np.array([0.0, 0.0, 10.0, 5.0]))],
            999: [(2, np.array([5.0, 5.0, 15.0, 15.0]))],  # Not in frame_map
        }
        path = write_mot_tracker(tmp_path, "cam_a", "OKSort", results, frame_map)
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1


class TestWriteSeqinfo:
    """Tests for seqinfo.ini writer."""

    def test_creates_valid_ini(self, tmp_path: Path) -> None:
        frame_map = {10: 1, 20: 2, 30: 3}
        path = write_seqinfo(tmp_path, "cam_a", frame_map)
        assert path.exists()
        content = path.read_text()
        assert "name = cam_a" in content
        assert "seqLength = 3" in content.replace("seqlength", "seqLength")

    def test_custom_dimensions(self, tmp_path: Path) -> None:
        frame_map = {1: 1}
        path = write_seqinfo(
            tmp_path, "cam_b", frame_map, img_width=640, img_height=480
        )
        content = path.read_text()
        assert "640" in content
        assert "480" in content
