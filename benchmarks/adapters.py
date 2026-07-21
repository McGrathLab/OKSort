"""Format adapters: OBB-to-bbox conversion and MOTChallenge file writers."""

from __future__ import annotations

from collections.abc import Iterator
from configparser import ConfigParser
from pathlib import Path

import numpy as np


def obb_to_bbox(obb_points: np.ndarray) -> tuple[float, float, float, float]:
    """Convert oriented bounding box corners to axis-aligned bbox.

    Args:
        obb_points: OBB corner coordinates of shape (4, 2).

    Returns:
        Tuple (x1, y1, x2, y2) of the axis-aligned bounding rectangle.
    """
    x1 = float(obb_points[:, 0].min())
    y1 = float(obb_points[:, 1].min())
    x2 = float(obb_points[:, 0].max())
    y2 = float(obb_points[:, 1].max())
    return x1, y1, x2, y2


def obb_to_bbox_batch(obb_points: np.ndarray) -> np.ndarray:
    """Convert a batch of OBB corners to axis-aligned bboxes.

    Args:
        obb_points: OBB corner coordinates of shape (N, 4, 2).

    Returns:
        Array of shape (N, 4) with columns [x1, y1, x2, y2].
    """
    x1 = obb_points[:, :, 0].min(axis=1)
    y1 = obb_points[:, :, 1].min(axis=1)
    x2 = obb_points[:, :, 0].max(axis=1)
    y2 = obb_points[:, :, 1].max(axis=1)
    return np.column_stack([x1, y1, x2, y2])


def obb_to_cxcywha(obb_points: np.ndarray, obb_angles: np.ndarray) -> np.ndarray:
    """Convert OBB corners + angles to boxmot OBB format.

    Args:
        obb_points: OBB corner coordinates of shape (N, 4, 2).
        obb_angles: OBB angles in radians of shape (N,).

    Returns:
        Array of shape (N, 5) with columns [cx, cy, w, h, angle_degrees].
    """
    cx = obb_points[:, :, 0].mean(axis=1)
    cy = obb_points[:, :, 1].mean(axis=1)
    w = np.linalg.norm(obb_points[:, 1] - obb_points[:, 0], axis=1)
    h = np.linalg.norm(obb_points[:, 2] - obb_points[:, 1], axis=1)
    angle_deg = np.degrees(obb_angles)
    return np.column_stack([cx, cy, w, h, angle_deg])


def write_mot_gt(
    output_dir: Path,
    camera: str,
    frames_iter: Iterator[tuple[int, list[dict]]],
    frame_map: dict[int, int],
) -> Path:
    """Write MOTChallenge ground-truth file from HDF5 detection data.

    Excludes detections with gt_fish_id == -1 (false positives).
    Remaps gt_fish_id to positive integers starting from 1.

    Args:
        output_dir: Root directory for MOTChallenge structure.
        camera: Camera/sequence name.
        frames_iter: Iterator yielding (frame_number, detections) tuples.
        frame_map: Mapping from original frame numbers to contiguous
            1-indexed frame IDs.

    Returns:
        Path to the written gt.txt file.
    """
    gt_dir = output_dir / "gt" / "mot_challenge" / camera / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "gt.txt"

    # Collect unique GT IDs for remapping to positive 1-indexed
    all_gt_ids: set[int] = set()
    rows: list[tuple[int, list[dict]]] = []
    for frame_num, dets in frames_iter:
        rows.append((frame_num, dets))
        for det in dets:
            gid = det["gt_fish_id"]
            if gid != -1:
                all_gt_ids.add(gid)

    id_remap = {gid: idx + 1 for idx, gid in enumerate(sorted(all_gt_ids))}

    lines: list[str] = []
    for frame_num, dets in rows:
        mapped_frame = frame_map[frame_num]
        seen_ids: set[int] = set()
        for det in dets:
            gid = det["gt_fish_id"]
            if gid == -1:
                continue
            tid = id_remap[gid]
            # Deduplicate: keep first detection per GT ID per frame
            if tid in seen_ids:
                continue
            if np.any(np.isnan(det["obb_points"])):
                continue
            seen_ids.add(tid)
            x1, y1, x2, y2 = obb_to_bbox(det["obb_points"])
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue
            lines.append(
                f"{mapped_frame},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,1,1.0"
            )

    gt_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return gt_path


def write_mot_gt_bbox(
    output_dir: Path,
    seq_name: str,
    frames_iter: Iterator[tuple[int, list[dict]]],
    frame_map: dict[int, int],
) -> Path:
    """Write MOTChallenge ground-truth file from bbox-native detection data.

    Bbox-native counterpart of :func:`write_mot_gt` for datasets that ship
    axis-aligned boxes directly (e.g. PoseTrack21, 3D-POP) instead of
    AquaPose's OBB corners. Reads ``det["bbox"]`` ([x1, y1, x2, y2]) and
    ``det["gt_track_id"]`` instead of ``det["obb_points"]``/
    ``det["gt_fish_id"]``. Remaps raw gt_track_ids to positive 1..N
    (mirrors :func:`write_mot_gt`'s id_remap pattern).

    Args:
        output_dir: Root directory for MOTChallenge structure.
        seq_name: Sequence name.
        frames_iter: Iterator yielding (frame_number, detections) tuples.
        frame_map: Mapping from original frame numbers to contiguous
            1-indexed frame IDs.

    Returns:
        Path to the written gt.txt file.
    """
    gt_dir = output_dir / "gt" / "mot_challenge" / seq_name / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "gt.txt"

    all_gt_ids: set[int] = set()
    rows: list[tuple[int, list[dict]]] = []
    for frame_num, dets in frames_iter:
        rows.append((frame_num, dets))
        for det in dets:
            all_gt_ids.add(det["gt_track_id"])

    id_remap = {gid: idx + 1 for idx, gid in enumerate(sorted(all_gt_ids))}

    lines: list[str] = []
    for frame_num, dets in rows:
        mapped_frame = frame_map[frame_num]
        seen_ids: set[int] = set()
        for det in dets:
            gid = det["gt_track_id"]
            tid = id_remap[gid]
            # Deduplicate: keep first detection per GT ID per frame
            if tid in seen_ids:
                continue
            bbox = np.asarray(det["bbox"], dtype=float)
            if not np.all(np.isfinite(bbox)):
                continue
            seen_ids.add(tid)
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue
            lines.append(
                f"{mapped_frame},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,1,1.0"
            )

    gt_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return gt_path


def write_mot_tracker(
    output_dir: Path,
    camera: str,
    tracker_name: str,
    per_frame_results: dict[int, list[tuple[int, np.ndarray]]],
    frame_map: dict[int, int],
) -> Path:
    """Write MOTChallenge tracker output file.

    Args:
        output_dir: Root directory for MOTChallenge structure.
        camera: Camera/sequence name.
        tracker_name: Name of the tracker (e.g., "OKSort", "ByteTrack").
        per_frame_results: Maps original frame number to list of
            (track_id, bbox_xyxy) tuples.
        frame_map: Mapping from original frame numbers to contiguous
            1-indexed frame IDs.

    Returns:
        Path to the written tracker output file.
    """
    tracker_dir = output_dir / "trackers" / "mot_challenge" / tracker_name / "data"
    tracker_dir.mkdir(parents=True, exist_ok=True)
    tracker_path = tracker_dir / f"{camera}.txt"

    lines: list[str] = []
    for frame_num in sorted(per_frame_results.keys()):
        if frame_num not in frame_map:
            continue
        mapped_frame = frame_map[frame_num]
        for track_id, bbox_xyxy in per_frame_results[frame_num]:
            if np.any(np.isnan(bbox_xyxy)) or np.any(np.isinf(bbox_xyxy)):
                continue
            x1, y1, x2, y2 = bbox_xyxy
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue
            lines.append(
                f"{mapped_frame},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},-1,-1,-1,-1"
            )

    tracker_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return tracker_path


def write_seqinfo(
    output_dir: Path,
    camera: str,
    frame_map: dict[int, int],
    img_width: int = 1920,
    img_height: int = 1080,
    seq_length: int | None = None,
) -> Path:
    """Write MOTChallenge seqinfo.ini for a sequence.

    Args:
        output_dir: Root directory for MOTChallenge structure.
        camera: Camera/sequence name.
        frame_map: Mapping from original frame numbers to contiguous
            1-indexed frame IDs.
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        seq_length: Declared sequence length (highest valid MOT frame
            number) for TrackEval. Defaults to ``len(frame_map)``, which
            is correct when frame_map renumbers frames to a contiguous
            1..N range (e.g. AquaPose). For datasets whose frame_map is
            an identity map over a sparse subset of frames (e.g.
            PoseTrack21's labeled-frames-only mapping), pass
            ``max(frame_map.values())`` explicitly so TrackEval doesn't
            reject GT rows whose frame number exceeds the labeled-frame
            count.

    Returns:
        Path to the written seqinfo.ini file.
    """
    seq_dir = output_dir / "gt" / "mot_challenge" / camera
    seq_dir.mkdir(parents=True, exist_ok=True)
    seqinfo_path = seq_dir / "seqinfo.ini"

    resolved_seq_length = seq_length if seq_length is not None else len(frame_map)

    config = ConfigParser()
    config["Sequence"] = {
        "name": camera,
        "imDir": "img1",
        "frameRate": "30",
        "seqLength": str(resolved_seq_length),
        "imWidth": str(img_width),
        "imHeight": str(img_height),
        "imExt": ".jpg",
    }

    with open(seqinfo_path, "w", encoding="utf-8") as f:
        config.write(f)

    return seqinfo_path
