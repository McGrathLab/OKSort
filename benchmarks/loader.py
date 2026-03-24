"""HDF5 data loading for AquaPose benchmark sequences."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SequenceInfo:
    """Metadata for a single camera sequence in the HDF5 file.

    Args:
        camera: Camera identifier string (e.g., "e3v829d").
        n_detections: Total number of detection rows.
        n_frames: Number of unique frame numbers.
        frame_range: (min_frame, max_frame) tuple of original frame numbers.
        unique_gt_ids: Sorted list of ground-truth IDs excluding -1.
        frame_map: Mapping from original sparse frame numbers to contiguous
            1-indexed frame IDs for MOTChallenge output.
    """

    camera: str
    n_detections: int
    n_frames: int
    frame_range: tuple[int, int]
    unique_gt_ids: list[int]
    frame_map: dict[int, int] = field(repr=False)


def load_sequences(h5_path: str | Path) -> dict[str, SequenceInfo]:
    """Load sequence metadata for all cameras in an HDF5 file.

    Args:
        h5_path: Path to the AquaPose gt_2d_tracking.h5 file.

    Returns:
        Dict mapping camera name to SequenceInfo with frame counts,
        GT IDs, and a frame_map for contiguous frame renumbering.

    Raises:
        FileNotFoundError: If h5_path does not exist.
    """
    import h5py

    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    sequences: dict[str, SequenceInfo] = {}

    with h5py.File(h5_path, "r") as f:
        for camera in sorted(f.keys()):
            group = f[camera]
            frames = group["frame"][:]
            gt_ids = group["gt_fish_id"][:]

            unique_frames = np.unique(frames)
            frame_map = {
                int(orig): idx + 1
                for idx, orig in enumerate(unique_frames)
            }

            unique_gt = sorted(set(int(x) for x in gt_ids if x != -1))

            sequences[camera] = SequenceInfo(
                camera=camera,
                n_detections=len(frames),
                n_frames=len(unique_frames),
                frame_range=(int(frames.min()), int(frames.max())),
                unique_gt_ids=unique_gt,
                frame_map=frame_map,
            )

    return sequences


def iter_frames(
    h5_path: str | Path, camera: str
) -> Iterator[tuple[int, list[dict]]]:
    """Iterate per-frame detections for a camera sequence.

    Yields (original_frame_number, detections) tuples in frame order.
    Each detection is a dict with keys: keypoints, keypoint_conf,
    obb_points, obb_angle, det_confidence, gt_fish_id.

    Args:
        h5_path: Path to the AquaPose gt_2d_tracking.h5 file.
        camera: Camera identifier string.

    Yields:
        Tuples of (frame_number, list_of_detection_dicts).

    Raises:
        FileNotFoundError: If h5_path does not exist.
        KeyError: If camera is not found in the HDF5 file.
    """
    import h5py

    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if camera not in f:
            raise KeyError(f"Camera '{camera}' not found in {h5_path}")

        group = f[camera]

        # Load all arrays into memory for this camera
        frames = group["frame"][:]
        keypoints = group["keypoints"][:]
        keypoint_conf = group["keypoint_conf"][:]
        obb_points = group["obb_points"][:]
        obb_angle = group["obb_angle"][:]
        det_confidence = group["det_confidence"][:]
        gt_fish_id = group["gt_fish_id"][:]

    # Group by frame number and yield in order
    unique_frames = np.unique(frames)
    for frame_num in unique_frames:
        mask = frames == frame_num
        indices = np.where(mask)[0]

        detections: list[dict] = []
        for idx in indices:
            detections.append({
                "keypoints": keypoints[idx],  # (6, 2)
                "keypoint_conf": keypoint_conf[idx],  # (6,)
                "obb_points": obb_points[idx],  # (4, 2)
                "obb_angle": float(obb_angle[idx]),
                "det_confidence": float(det_confidence[idx]),
                "gt_fish_id": int(gt_fish_id[idx]),
            })

        yield int(frame_num), detections
