"""Unit tests for benchmarks.pop3d_loader -- 3D-POP per-camera loader.

These tests run entirely against a SYNTHETIC FIXTURE built in tmp_path (see
``make_pop3d_fixture`` below). The raw 3D-POP dataset is NOT downloaded on
this machine and is NOT required to run these tests -- no module-level
skip is needed since the fixture is self-contained.

Column matching for keypoints is by name SUFFIX (endswith), never a
hardcoded prefix, because the real body-keypoint column prefix
("bd_" vs. something else) is unverified until a real CSV is opened
(RESOLVE ON DOWNLOAD item 1 in benchmarks/pop3d_loader.py).
``test_prefix_independence`` proves this directly by building a second
fixture variant with a different (deliberately wrong-guess) body prefix
and confirming identical parsed output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.pop3d_loader import (
    POP3D_KEYPOINT_NAMES,
    SequenceInfo,
    iter_frames,
    load_sequences,
)

# --- Fixture constants -----------------------------------------------------

SEQ_NAME = "Sequence1_n01_01072022"
SINGLE_BIRD_SEQ_NAME = "SequenceSolo_n01_01072022"
BIRDS = ["452_0107", "452_0200"]
FRAMES = [0, 1, 2]  # raw, 0-indexed CSV "frame" column values

# Keypoint order matches benchmarks.pop3d_loader.POP3D_KEYPOINT_NAMES.
_KEYPOINT_ORDER = [
    "beak",
    "nose",
    "leftEye",
    "rightEye",
    "leftShoulder",
    "rightShoulder",
    "topKeel",
    "bottomKeel",
    "tail",
]
# Ignored raw mocap marker names (NOT among the 9 real keypoints).
_MARKER_NAMES = ["bp1", "hd1"]
# Head-derived keypoints are confirmed "hd_"-prefixed; body-derived
# keypoints use a parameterized (unverified) prefix.
_HEAD_KEYPOINTS = {"beak", "nose", "leftEye", "rightEye"}


def _keypoint_column_prefix(name: str, body_prefix: str) -> str:
    return "hd_" if name in _HEAD_KEYPOINTS else body_prefix


def _write_keypoint_csv(path: Path, body_prefix: str, cam: int) -> None:
    header = ["Unnamed: 0", "frame"]
    for bird in BIRDS:
        for marker in _MARKER_NAMES:
            header += [f"{bird}_{marker}_x", f"{bird}_{marker}_y"]
        for name in _KEYPOINT_ORDER:
            prefix = _keypoint_column_prefix(name, body_prefix)
            header += [f"{bird}_{prefix}{name}_x", f"{bird}_{prefix}{name}_y"]

    lines = [",".join(header)]
    for idx, frame in enumerate(FRAMES):
        cells = [str(idx), str(frame)]
        for bird_idx, bird in enumerate(BIRDS):
            base = 100.0 + bird_idx * 500.0 + frame * 10.0 + cam
            values: dict[str, tuple[float, float]] = {
                "bp1": (base + 1.0, base + 1.5),
                "hd1": (base + 2.0, base + 2.5),
            }
            for kp_idx, name in enumerate(_KEYPOINT_ORDER):
                values[name] = (
                    base + 10.0 * (kp_idx + 1),
                    base + 10.0 * (kp_idx + 1) + 0.5,
                )

            for marker in _MARKER_NAMES:
                x, y = values[marker]
                cells += [str(x), str(y)]
            for name in _KEYPOINT_ORDER:
                # Inject a NaN for bird[0]'s "nose" keypoint on frame 1 to
                # exercise the missing-keypoint path.
                if bird == BIRDS[0] and frame == 1 and name == "nose":
                    cells += ["", ""]
                else:
                    x, y = values[name]
                    cells += [str(x), str(y)]
        lines.append(",".join(cells))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_bbox_csv(path: Path, cam: int) -> None:
    header = ["Unnamed: 0", "frame"]
    for bird in BIRDS:
        header += [
            f"{bird}_BBox_x",
            f"{bird}_BBox_y",
            f"{bird}_BBox_w",
            f"{bird}_BBox_h",
        ]

    lines = [",".join(header)]
    for idx, frame in enumerate(FRAMES):
        cells = [str(idx), str(frame)]
        for bird_idx, _bird in enumerate(BIRDS):
            x = 50.0 + bird_idx * 300.0 + frame * 5.0 + cam
            y = 40.0 + bird_idx * 300.0 + frame * 5.0 + cam
            w = 80.0
            h = 100.0
            cells += [str(x), str(y), str(w), str(h)]
        lines.append(",".join(cells))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_pop3d_fixture(root: Path, *, body_prefix: str = "bd_") -> Path:
    """Build a tiny synthetic 3D-POP directory tree at ``root``.

    Reusable across test modules (e.g. test_pop3d_evaluate.py) so the K=9
    fixture only needs to be defined once. ``body_prefix`` is
    parameterized so callers can prove column matching is robust to the
    unverified real body-keypoint prefix (Open Question 1) -- see
    ``test_prefix_independence`` below.

    Args:
        root: Directory under which the fixture tree is built (typically
            a pytest tmp_path or a subdirectory of one).
        body_prefix: Column-name prefix used for the 5 body-derived
            keypoints (leftShoulder, rightShoulder, topKeel, bottomKeel,
            tail). Defaults to the inferred (unverified) "bd_".

    Returns:
        The fixture root directory (same as ``root``, for chaining).
    """
    root.mkdir(parents=True, exist_ok=True)
    dataset_dir = root / "Dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    metadata_lines = [
        "Sequence,IndividualNum,Subjects",
        f"{SEQ_NAME},2,{';'.join(BIRDS)}",
        f"{SINGLE_BIRD_SEQ_NAME},1,{BIRDS[0]}",
    ]
    (dataset_dir / "Pop3DMetadata.csv").write_text(
        "\n".join(metadata_lines) + "\n", encoding="utf-8"
    )

    ann_dir = root / SEQ_NAME / "Annotation"
    ann_dir.mkdir(parents=True, exist_ok=True)

    for cam in (1, 2):
        _write_keypoint_csv(
            ann_dir / f"{SEQ_NAME}-Cam{cam}-Keypoint2D.csv", body_prefix, cam
        )
        _write_bbox_csv(ann_dir / f"{SEQ_NAME}-Cam{cam}-BBox.csv", cam)

    return root


def _expected_bbox(bird_idx: int, frame: int, cam: int) -> np.ndarray:
    x = 50.0 + bird_idx * 300.0 + frame * 5.0 + cam
    y = 40.0 + bird_idx * 300.0 + frame * 5.0 + cam
    w = 80.0
    h = 100.0
    return np.array([x, y, x + w, y + h])


class TestLoadSequences:
    """Tests for load_sequences against the synthetic fixture."""

    def test_load_sequences_multi_bird_only(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        sequences = load_sequences(root)

        assert f"{SEQ_NAME}_Cam1" in sequences
        assert f"{SEQ_NAME}_Cam2" in sequences
        assert not any(SINGLE_BIRD_SEQ_NAME in key for key in sequences)
        assert len(sequences) == 2

    def test_sequence_info_shape(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        sequences = load_sequences(root)
        info = sequences[f"{SEQ_NAME}_Cam1"]

        assert isinstance(info, SequenceInfo)
        assert info.n_frames == len(FRAMES)
        assert info.unique_gt_ids == [1, 2]

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_sequences(tmp_path / "nonexistent")


class TestIterFrames:
    """Tests for iter_frames against the synthetic fixture."""

    def test_iter_frames_dict_keys(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        _frame_num, detections = next(iter(iter_frames(root, f"{SEQ_NAME}_Cam1")))

        expected_keys = {
            "keypoints",
            "keypoint_conf",
            "bbox",
            "det_confidence",
            "gt_track_id",
        }
        assert set(detections[0].keys()) == expected_keys

    def test_k9_shapes(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        _frame_num, detections = next(iter(iter_frames(root, f"{SEQ_NAME}_Cam1")))
        det = detections[0]

        assert det["keypoints"].shape == (9, 2)
        assert det["keypoint_conf"].shape == (9,)

        bbox = det["bbox"]
        assert len(bbox) == 4
        x1, y1, x2, y2 = bbox
        assert x2 > x1
        assert y2 > y1

    def test_keypoint_order_constant(self) -> None:
        assert POP3D_KEYPOINT_NAMES == _KEYPOINT_ORDER
        assert "beak" in POP3D_KEYPOINT_NAMES
        assert "nose" in POP3D_KEYPOINT_NAMES

    def test_nan_keypoint_is_conf_zero_safe_coord(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        frames = list(iter_frames(root, f"{SEQ_NAME}_Cam1"))

        # Raw frame 1 (0-indexed) is mapped to frame number 2 (raw + 1).
        target = next(f for f in frames if f[0] == 2)
        _frame_num, detections = target
        det = next(d for d in detections if d["gt_track_id"] == 1)

        nose_idx = POP3D_KEYPOINT_NAMES.index("nose")
        assert det["keypoint_conf"][nose_idx] == 0.0
        assert tuple(det["keypoints"][nose_idx]) == (0.0, 0.0)

        # Every other keypoint on this detection is present.
        other_indices = [i for i in range(9) if i != nose_idx]
        assert np.all(det["keypoint_conf"][other_indices] == 1.0)

    def test_identity_from_subjects(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        frames = list(iter_frames(root, f"{SEQ_NAME}_Cam1"))

        assert len(frames) == len(FRAMES)
        for _frame_num, detections in frames:
            ids = sorted(d["gt_track_id"] for d in detections)
            assert ids == [1, 2]

    def test_bbox_from_bbox_csv(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        frames = list(iter_frames(root, f"{SEQ_NAME}_Cam1"))

        for frame_idx, (_frame_num, detections) in enumerate(frames):
            raw_frame = FRAMES[frame_idx]
            for det in detections:
                bird_idx = det["gt_track_id"] - 1
                expected = _expected_bbox(bird_idx, raw_frame, cam=1)
                assert np.allclose(det["bbox"], expected)

    def test_seq_name_not_found(self, tmp_path: Path) -> None:
        root = make_pop3d_fixture(tmp_path / "fixture")
        with pytest.raises(KeyError):
            list(iter_frames(root, "nonexistent_Cam1"))

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            list(iter_frames(tmp_path / "nonexistent", f"{SEQ_NAME}_Cam1"))

    def test_prefix_independence(self, tmp_path: Path) -> None:
        """Proves column matching is by SUFFIX (endswith), not a hardcoded
        prefix -- robust to Open Question 1 (real body-keypoint prefix is
        unverified). A "body_"-prefixed fixture variant must parse
        identically to the "bd_"-prefixed default."""
        root_default = make_pop3d_fixture(tmp_path / "default", body_prefix="bd_")
        root_alt = make_pop3d_fixture(tmp_path / "alt", body_prefix="body_")

        frames_default = list(iter_frames(root_default, f"{SEQ_NAME}_Cam1"))
        frames_alt = list(iter_frames(root_alt, f"{SEQ_NAME}_Cam1"))

        assert len(frames_default) == len(frames_alt)
        for (fn_d, dets_d), (fn_a, dets_a) in zip(
            frames_default, frames_alt, strict=True
        ):
            assert fn_d == fn_a
            assert len(dets_d) == len(dets_a)
            for det_d, det_a in zip(
                sorted(dets_d, key=lambda d: d["gt_track_id"]),
                sorted(dets_a, key=lambda d: d["gt_track_id"]),
                strict=True,
            ):
                assert np.allclose(det_d["keypoints"], det_a["keypoints"])
                assert np.array_equal(det_d["keypoint_conf"], det_a["keypoint_conf"])
                assert np.allclose(det_d["bbox"], det_a["bbox"])
