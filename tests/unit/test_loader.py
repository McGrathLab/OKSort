"""Unit tests for benchmarks.loader — HDF5 loading and per-frame iteration."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmarks.loader import SequenceInfo, iter_frames, load_sequences


def create_mock_h5(path: Path, cameras_data: dict) -> None:
    """Create a mock HDF5 file matching AquaPose gt_2d_tracking.h5 schema.

    Args:
        path: Output file path.
        cameras_data: Dict mapping camera name to dict of arrays:
            frame, gt_fish_id, keypoints, keypoint_conf, det_confidence,
            obb_points, obb_angle.
    """
    with h5py.File(path, "w") as f:
        for camera, data in cameras_data.items():
            g = f.create_group(camera)
            for key, arr in data.items():
                g.create_dataset(key, data=np.asarray(arr))


@pytest.fixture()
def mock_h5(tmp_path: Path) -> Path:
    """Create a simple mock HDF5 with two cameras."""
    n_kpts = 6
    # Camera A: 5 detections across 3 frames (sparse: 10, 20, 30)
    cam_a = {
        "frame": np.array([10, 10, 20, 20, 30], dtype=np.int32),
        "gt_fish_id": np.array([1, 2, 1, -1, 2], dtype=np.int32),
        "keypoints": np.random.rand(5, n_kpts, 2).astype(np.float32),
        "keypoint_conf": np.random.rand(5, n_kpts).astype(np.float32),
        "det_confidence": np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32),
        "obb_points": np.random.rand(5, 4, 2).astype(np.float32) * 100,
        "obb_angle": np.random.rand(5).astype(np.float32),
    }
    # Camera B: 2 detections in 1 frame
    cam_b = {
        "frame": np.array([5, 5], dtype=np.int32),
        "gt_fish_id": np.array([0, 1], dtype=np.int32),
        "keypoints": np.random.rand(2, n_kpts, 2).astype(np.float32),
        "keypoint_conf": np.random.rand(2, n_kpts).astype(np.float32),
        "det_confidence": np.array([0.95, 0.85], dtype=np.float32),
        "obb_points": np.random.rand(2, 4, 2).astype(np.float32) * 100,
        "obb_angle": np.random.rand(2).astype(np.float32),
    }
    path = tmp_path / "test.h5"
    create_mock_h5(path, {"cam_a": cam_a, "cam_b": cam_b})
    return path


class TestLoadSequences:
    """Tests for load_sequences."""

    def test_returns_all_cameras(self, mock_h5: Path) -> None:
        seqs = load_sequences(mock_h5)
        assert set(seqs.keys()) == {"cam_a", "cam_b"}

    def test_camera_a_metadata(self, mock_h5: Path) -> None:
        seqs = load_sequences(mock_h5)
        info = seqs["cam_a"]
        assert isinstance(info, SequenceInfo)
        assert info.camera == "cam_a"
        assert info.n_detections == 5
        assert info.n_frames == 3
        assert info.frame_range == (10, 30)
        # gt_fish_id -1 is excluded from unique_gt_ids
        assert info.unique_gt_ids == [1, 2]

    def test_camera_b_metadata(self, mock_h5: Path) -> None:
        seqs = load_sequences(mock_h5)
        info = seqs["cam_b"]
        assert info.n_detections == 2
        assert info.n_frames == 1
        assert info.unique_gt_ids == [0, 1]

    def test_frame_map_contiguous(self, mock_h5: Path) -> None:
        seqs = load_sequences(mock_h5)
        fm = seqs["cam_a"].frame_map
        # Sparse frames 10, 20, 30 -> 1, 2, 3
        assert fm == {10: 1, 20: 2, 30: 3}

    def test_frame_map_single_frame(self, mock_h5: Path) -> None:
        seqs = load_sequences(mock_h5)
        fm = seqs["cam_b"].frame_map
        assert fm == {5: 1}

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_sequences(tmp_path / "nonexistent.h5")


class TestIterFrames:
    """Tests for iter_frames."""

    def test_yields_correct_frame_count(self, mock_h5: Path) -> None:
        frames = list(iter_frames(mock_h5, "cam_a"))
        assert len(frames) == 3

    def test_frame_order(self, mock_h5: Path) -> None:
        frames = list(iter_frames(mock_h5, "cam_a"))
        frame_nums = [fn for fn, _ in frames]
        assert frame_nums == [10, 20, 30]

    def test_detections_per_frame(self, mock_h5: Path) -> None:
        frames = list(iter_frames(mock_h5, "cam_a"))
        # Frame 10 has 2 detections, frame 20 has 2, frame 30 has 1
        assert len(frames[0][1]) == 2
        assert len(frames[1][1]) == 2
        assert len(frames[2][1]) == 1

    def test_detection_dict_keys(self, mock_h5: Path) -> None:
        frames = list(iter_frames(mock_h5, "cam_a"))
        det = frames[0][1][0]
        expected_keys = {
            "keypoints",
            "keypoint_conf",
            "obb_points",
            "obb_angle",
            "det_confidence",
            "gt_fish_id",
        }
        assert set(det.keys()) == expected_keys

    def test_detection_array_shapes(self, mock_h5: Path) -> None:
        frames = list(iter_frames(mock_h5, "cam_a"))
        det = frames[0][1][0]
        assert det["keypoints"].shape == (6, 2)
        assert det["keypoint_conf"].shape == (6,)
        assert det["obb_points"].shape == (4, 2)
        assert isinstance(det["obb_angle"], float)
        assert isinstance(det["det_confidence"], float)
        assert isinstance(det["gt_fish_id"], int)

    def test_includes_false_positive_detections(self, mock_h5: Path) -> None:
        """gt_fish_id == -1 rows are included (filtering is downstream)."""
        frames = list(iter_frames(mock_h5, "cam_a"))
        # Frame 20 has gt_fish_id [1, -1]
        gt_ids = [d["gt_fish_id"] for d in frames[1][1]]
        assert -1 in gt_ids

    def test_camera_not_found(self, mock_h5: Path) -> None:
        with pytest.raises(KeyError, match="nonexistent"):
            list(iter_frames(mock_h5, "nonexistent"))

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            list(iter_frames(tmp_path / "nonexistent.h5", "cam_a"))
