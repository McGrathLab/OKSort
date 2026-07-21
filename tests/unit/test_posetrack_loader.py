"""Unit tests for benchmarks.posetrack_loader — PoseTrack21 val-split loading.

These tests run against the real, downloaded PoseTrack21 val annotations on
disk (gitignored). The whole module is skipped when that data is absent so
CI without the dataset still passes cleanly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.posetrack_loader import (
    POSETRACK_KEYPOINT_NAMES,
    SequenceInfo,
    iter_frames,
    load_sequences,
)

POSETRACK_VAL_ROOT = Path("data/PoseTrack21/posetrack_mot/mot/val")
SEQ = "000342_mpii_test"

pytestmark = pytest.mark.skipif(
    not POSETRACK_VAL_ROOT.exists(), reason="PoseTrack21 val data not present"
)


@pytest.fixture(scope="module")
def sequences() -> dict[str, SequenceInfo]:
    return load_sequences(POSETRACK_VAL_ROOT)


@pytest.fixture(scope="module")
def seq_frames() -> list[tuple[int, list[dict]]]:
    return list(iter_frames(POSETRACK_VAL_ROOT, SEQ))


class TestLoadSequences:
    """Tests for load_sequences against the real val split."""

    def test_load_sequences_returns_170_sequences(
        self, sequences: dict[str, SequenceInfo]
    ) -> None:
        assert len(sequences) == 170
        assert SEQ in sequences

    def test_sequence_info_shape(self, sequences: dict[str, SequenceInfo]) -> None:
        info = sequences[SEQ]
        assert isinstance(info, SequenceInfo)
        # MOT gt.txt ids for this sequence, NOT COCO track_ids {0, 1}.
        assert set(info.unique_gt_ids) == {13, 14}

        dense_frame_count = 0
        gt_txt = POSETRACK_VAL_ROOT / SEQ / "gt" / "gt.txt"
        with open(gt_txt) as f:
            dense_frame_count = len({line.split(",")[0] for line in f if line.strip()})

        assert info.n_frames < dense_frame_count

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_sequences(tmp_path / "nonexistent")


class TestIterFrames:
    """Tests for iter_frames against the real val split."""

    def test_iter_frames_yields_only_labeled_frames(
        self, seq_frames: list[tuple[int, list[dict]]]
    ) -> None:
        assert len(seq_frames) > 0
        for _frame_num, detections in seq_frames:
            assert len(detections) >= 1
            assert any(det["keypoint_conf"].sum() > 0 for det in detections)

    def test_detection_dict_keys(
        self, seq_frames: list[tuple[int, list[dict]]]
    ) -> None:
        _frame_num, detections = seq_frames[0]
        det = detections[0]
        expected_keys = {
            "keypoints",
            "keypoint_conf",
            "bbox",
            "det_confidence",
            "gt_track_id",
        }
        assert set(det.keys()) == expected_keys

    def test_detection_array_shapes(
        self, seq_frames: list[tuple[int, list[dict]]]
    ) -> None:
        _frame_num, detections = seq_frames[0]
        det = detections[0]
        assert det["keypoints"].shape == (17, 2)
        assert det["keypoints"].dtype.kind == "f"
        assert det["keypoint_conf"].shape == (17,)
        assert det["keypoint_conf"].dtype.kind == "f"

        bbox = det["bbox"]
        assert len(bbox) == 4
        x1, y1, x2, y2 = bbox
        assert x2 > x1
        assert y2 > y1

        assert det["det_confidence"] == 1.0
        assert isinstance(det["gt_track_id"], int)
        assert det["gt_track_id"] in {13, 14}

    def test_keypoint_conf_binary(
        self, seq_frames: list[tuple[int, list[dict]]]
    ) -> None:
        _frame_num, detections = seq_frames[0]
        for det in detections:
            unique_conf = set(np.unique(det["keypoint_conf"]).tolist())
            assert unique_conf <= {0.0, 1.0}

    def test_unlabeled_keypoint_safe_coord(
        self, seq_frames: list[tuple[int, list[dict]]]
    ) -> None:
        found_unlabeled = False
        for _frame_num, detections in seq_frames:
            for det in detections:
                conf = det["keypoint_conf"]
                coords = det["keypoints"]
                unlabeled = conf == 0.0
                if unlabeled.any():
                    found_unlabeled = True
                    assert np.all(coords[unlabeled] == 0.0)
        assert found_unlabeled, "expected at least one unlabeled keypoint in sequence"

    def test_seq_name_not_found(self) -> None:
        with pytest.raises(KeyError, match="nonexistent"):
            list(iter_frames(POSETRACK_VAL_ROOT, "nonexistent"))

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            list(iter_frames(tmp_path / "nonexistent", SEQ))


class TestKeypointNameConstant:
    """Tests for the module-level keypoint order constant."""

    def test_keypoint_name_constant(self) -> None:
        assert len(POSETRACK_KEYPOINT_NAMES) == 17
        assert POSETRACK_KEYPOINT_NAMES[0] == "nose"
        assert POSETRACK_KEYPOINT_NAMES[1] == "head_bottom"
        assert POSETRACK_KEYPOINT_NAMES[2] == "head_top"
