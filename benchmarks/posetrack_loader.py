"""MOTChallenge data loading for PoseTrack21 val-split benchmark sequences.

Mirrors the shape of ``benchmarks.loader`` (AquaPose HDF5 loader) so
``runners.py``/``evaluate.py`` can extend to a second dataset rather than
fork. Parses the shipped ``posetrack_mot/mot/val/<seq>/gt/{gt.txt,
gt_kpts.txt}`` MOTChallenge files directly -- the MOT ``id`` column is the
sole identity GT source (NOT the COCO JSON ``track_id``, which lives in a
separate, non-overlapping ID space).
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Exact keypoint order from PoseTrack21's category definition. NOT COCO-17
# order: PoseTrack21 replaces left_eye/right_eye with head_bottom/head_top.
POSETRACK_KEYPOINT_NAMES = [
    "nose",
    "head_bottom",
    "head_top",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
N_KEYPOINTS = 17


@dataclass(frozen=True)
class SequenceInfo:
    """Metadata for a single PoseTrack21 val sequence.

    Args:
        name: Sequence directory name (e.g., "000342_mpii_test").
        n_detections: Total number of labeled-frame detection rows.
        n_frames: Number of labeled frames (frames with >=1 non-zero
            keypoint block), strictly <= the dense gt.txt frame count.
        frame_range: (min_frame, max_frame) tuple over labeled frames.
        unique_gt_ids: Sorted list of MOT gt.txt ids present in the sequence.
        frame_map: Identity mapping {labeled_frame: labeled_frame} -- frame
            numbers are already 1-indexed contiguous per sequence, so no
            renumbering is needed (unlike AquaPose's sparse frame numbers).
    """

    name: str
    n_detections: int
    n_frames: int
    frame_range: tuple[int, int]
    unique_gt_ids: list[int]
    frame_map: dict[int, int] = field(repr=False)


def _parse_seq(
    seq_dir: Path,
) -> tuple[
    dict[tuple[int, int], tuple[float, float, float, float]],
    dict[tuple[int, int], np.ndarray],
    list[int],
]:
    """Parse gt.txt + gt_kpts.txt for one sequence directory.

    Returns:
        gt_by_key: (frame, id) -> (bb_left, bb_top, bb_width, bb_height).
        kpts_by_key: (frame, id) -> (17, 3) array of [x, y, vis].
        labeled_frames: sorted list of frame numbers with >=1 non-all-zero
            keypoint block.
    """
    gt_txt = seq_dir / "gt" / "gt.txt"
    kpts_txt = seq_dir / "gt" / "gt_kpts.txt"

    gt_by_key: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    with open(gt_txt, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            obj_id = int(float(row[1]))
            bb_left, bb_top, bb_w, bb_h = (float(v) for v in row[2:6])
            gt_by_key[(frame, obj_id)] = (bb_left, bb_top, bb_w, bb_h)

    kpts_by_key: dict[tuple[int, int], np.ndarray] = {}
    labeled_frame_set: set[int] = set()
    with open(kpts_txt, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            obj_id = int(float(row[1]))
            values = np.array([float(v) for v in row[2:]], dtype=float)
            kpts = values.reshape(N_KEYPOINTS, 3)
            kpts_by_key[(frame, obj_id)] = kpts
            if not np.all(kpts == 0):
                labeled_frame_set.add(frame)

    labeled_frames = sorted(labeled_frame_set)
    return gt_by_key, kpts_by_key, labeled_frames


def load_sequences(val_root: str | Path) -> dict[str, SequenceInfo]:
    """Load sequence metadata for all PoseTrack21 val sequences.

    Args:
        val_root: Path to .../posetrack_mot/mot/val.

    Returns:
        Dict mapping sequence name to SequenceInfo with labeled-frame
        counts, MOT GT ids, and an identity frame_map.

    Raises:
        FileNotFoundError: If val_root does not exist.
    """
    val_root = Path(val_root)
    if not val_root.exists():
        raise FileNotFoundError(f"PoseTrack21 val root not found: {val_root}")

    sequences: dict[str, SequenceInfo] = {}
    for seq_dir in sorted(p for p in val_root.iterdir() if p.is_dir()):
        gt_by_key, kpts_by_key, labeled_frames = _parse_seq(seq_dir)

        n_detections = sum(
            1
            for (frame, _obj_id), kpts in kpts_by_key.items()
            if frame in labeled_frames and not np.all(kpts == 0)
        )
        unique_ids = sorted({obj_id for _frame, obj_id in gt_by_key})

        if labeled_frames:
            frame_range = (labeled_frames[0], labeled_frames[-1])
        else:
            frame_range = (0, 0)

        frame_map = {frame: frame for frame in labeled_frames}

        sequences[seq_dir.name] = SequenceInfo(
            name=seq_dir.name,
            n_detections=n_detections,
            n_frames=len(labeled_frames),
            frame_range=frame_range,
            unique_gt_ids=unique_ids,
            frame_map=frame_map,
        )

    return sequences


def iter_frames(
    val_root: str | Path, seq_name: str
) -> Iterator[tuple[int, list[dict]]]:
    """Iterate per-frame detections for a PoseTrack21 val sequence.

    Yields (frame_number, detections) tuples in ascending labeled-frame
    order only (unlabeled frames -- all-zero keypoint blocks -- are
    skipped). Each detection is a dict with keys: keypoints, keypoint_conf,
    bbox, det_confidence, gt_track_id.

    Args:
        val_root: Path to .../posetrack_mot/mot/val.
        seq_name: Sequence directory name.

    Yields:
        Tuples of (frame_number, list_of_detection_dicts).

    Raises:
        FileNotFoundError: If val_root does not exist.
        KeyError: If seq_name is not found under val_root.
    """
    val_root = Path(val_root)
    if not val_root.exists():
        raise FileNotFoundError(f"PoseTrack21 val root not found: {val_root}")

    seq_dir = val_root / seq_name
    if not seq_dir.is_dir():
        raise KeyError(f"Sequence '{seq_name}' not found in {val_root}")

    gt_by_key, kpts_by_key, labeled_frames = _parse_seq(seq_dir)

    # Group (frame, id) keys by frame, restricted to labeled frames.
    keys_by_frame: dict[int, list[int]] = {frame: [] for frame in labeled_frames}
    for frame, obj_id in kpts_by_key:
        if frame in keys_by_frame and not np.all(kpts_by_key[(frame, obj_id)] == 0):
            keys_by_frame[frame].append(obj_id)

    for frame in labeled_frames:
        detections: list[dict] = []
        for obj_id in sorted(keys_by_frame[frame]):
            kpts = kpts_by_key[(frame, obj_id)]
            vis = kpts[:, 2]
            conf = np.where(vis > 0, 1.0, 0.0).astype(float)
            coords = kpts[:, :2].astype(float)
            coords[conf == 0.0] = 0.0

            bb_left, bb_top, bb_w, bb_h = gt_by_key[(frame, obj_id)]
            bbox = np.array(
                [bb_left, bb_top, bb_left + bb_w, bb_top + bb_h], dtype=float
            )

            detections.append(
                {
                    "keypoints": coords,
                    "keypoint_conf": conf,
                    "bbox": bbox,
                    "det_confidence": 1.0,
                    "gt_track_id": int(obj_id),
                }
            )

        yield frame, detections
