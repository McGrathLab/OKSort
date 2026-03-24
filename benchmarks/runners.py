"""Tracker execution runners for OKSort and boxmot competitors."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adapters import obb_to_bbox_batch
from .loader import iter_frames

logger = logging.getLogger(__name__)


@dataclass
class TrackerResult:
    """Result from running a single tracker on a single camera sequence.

    Args:
        tracker_name: Name of the tracker (e.g., "OKSort", "ByteTrack").
        per_frame_results: Maps original frame number to list of
            (track_id, bbox_xyxy) tuples.
        elapsed_seconds: Wall-clock execution time in seconds.
    """

    tracker_name: str
    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = field(
        default_factory=dict
    )
    elapsed_seconds: float = 0.0


def _obb_area(obb_points: np.ndarray) -> float:
    """Compute area of an oriented bounding box using the shoelace formula.

    Args:
        obb_points: OBB corner coordinates of shape (4, 2).

    Returns:
        Absolute area of the OBB polygon.
    """
    x = obb_points[:, 0]
    y = obb_points[:, 1]
    n = len(x)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += x[i] * y[j] - x[j] * y[i]
    return abs(area) / 2.0


def _track_to_bbox(keypoints: np.ndarray) -> np.ndarray:
    """Convert track keypoints to axis-aligned bounding box.

    Args:
        keypoints: Keypoint positions of shape (K, 2).

    Returns:
        Array [x1, y1, x2, y2] of the enclosing bbox.
    """
    x1 = float(keypoints[:, 0].min())
    y1 = float(keypoints[:, 1].min())
    x2 = float(keypoints[:, 0].max())
    y2 = float(keypoints[:, 1].max())
    return np.array([x1, y1, x2, y2])


def run_oksort(
    h5_path: str | Path,
    camera: str,
    *,
    sigmas: np.ndarray | None = None,
    heading_indices: tuple[int, int] | None = None,
    **tracker_kwargs,
) -> TrackerResult:
    """Run OKSort tracker on a camera sequence.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier string.
        sigmas: Per-keypoint OKS sigma values, shape (K,).
        heading_indices: Tuple (idx_from, idx_to) for OCM heading vector.
        **tracker_kwargs: Additional kwargs passed to KeypointTracker.

    Returns:
        TrackerResult with per-frame tracking results and timing.
    """
    from oksort import Detection, KeypointTracker

    n_keypoints = 6  # AquaPose fish skeleton
    tracker = KeypointTracker(
        n_keypoints=n_keypoints,
        sigmas=sigmas,
        heading_indices=heading_indices,
        **tracker_kwargs,
    )

    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = {}

    start = time.perf_counter()
    for frame_num, dets in iter_frames(h5_path, camera):
        detections = []
        for det in dets:
            scale = float(np.sqrt(_obb_area(det["obb_points"])))
            if scale <= 0:
                scale = 1.0
            detections.append(
                Detection(
                    keypoints=det["keypoints"],
                    keypoint_conf=det["keypoint_conf"],
                    scale=scale,
                    det_confidence=det["det_confidence"],
                )
            )

        tracks = tracker.update(detections)

        frame_tracks: list[tuple[int, np.ndarray]] = []
        for track in tracks:
            bbox = _track_to_bbox(track.keypoints)
            frame_tracks.append((track.track_id, bbox))

        per_frame_results[frame_num] = frame_tracks

    elapsed = time.perf_counter() - start

    return TrackerResult(
        tracker_name="OKSort",
        per_frame_results=per_frame_results,
        elapsed_seconds=elapsed,
    )


def run_boxmot_tracker(
    h5_path: str | Path,
    camera: str,
    tracker_class: type,
    *,
    tracker_name: str | None = None,
    tracker_kwargs: dict | None = None,
    img_shape: tuple[int, int] = (1080, 1920),
) -> TrackerResult:
    """Run a boxmot tracker on a camera sequence.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier string.
        tracker_class: boxmot tracker class (e.g., BYTETracker).
        tracker_name: Display name for the tracker. Defaults to class name.
        tracker_kwargs: Additional kwargs for tracker construction.
        img_shape: (height, width) for the dummy image.

    Returns:
        TrackerResult with per-frame tracking results and timing.
    """
    name = tracker_name or tracker_class.__name__
    tracker = tracker_class(**(tracker_kwargs or {}))
    dummy_img = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)

    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = {}

    start = time.perf_counter()
    for frame_num, dets in iter_frames(h5_path, camera):
        if not dets:
            per_frame_results[frame_num] = []
            continue

        # Stack OBB points and convert to xyxy
        obb_stack = np.stack([d["obb_points"] for d in dets])
        bboxes_xyxy = obb_to_bbox_batch(obb_stack)  # (N, 4)

        confs = np.array([d["det_confidence"] for d in dets])
        cls_ids = np.zeros(len(dets))

        # boxmot expects (N, 6): [x1, y1, x2, y2, conf, cls]
        det_array = np.column_stack([bboxes_xyxy, confs, cls_ids])

        try:
            result = tracker.update(det_array, dummy_img)
        except Exception:
            logger.warning(
                "Tracker %s failed on frame %d of %s, skipping",
                name,
                frame_num,
                camera,
            )
            per_frame_results[frame_num] = []
            continue

        frame_tracks: list[tuple[int, np.ndarray]] = []
        if result is not None and len(result) > 0:
            for row in result:
                track_id = int(row[4])
                bbox = row[:4].copy()
                frame_tracks.append((track_id, bbox))

        per_frame_results[frame_num] = frame_tracks

    elapsed = time.perf_counter() - start

    return TrackerResult(
        tracker_name=name,
        per_frame_results=per_frame_results,
        elapsed_seconds=elapsed,
    )


def run_all_trackers(
    h5_path: str | Path,
    camera: str,
    *,
    oksort_kwargs: dict | None = None,
) -> dict[str, TrackerResult]:
    """Run OKSort and all boxmot competitor trackers on a camera sequence.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier string.
        oksort_kwargs: Kwargs passed to run_oksort.

    Returns:
        Dict mapping tracker name to TrackerResult.
    """
    results: dict[str, TrackerResult] = {}

    # Run OKSort
    oksort_kw = oksort_kwargs or {}
    results["OKSort"] = run_oksort(h5_path, camera, **oksort_kw)

    # Run boxmot competitors
    try:
        from boxmot import BYTETracker, OCSORT, StrongSORT
    except ImportError:
        logger.warning(
            "boxmot not installed — skipping competitor trackers. "
            "Install with: pip install 'oksort[benchmark]'"
        )
        return results

    competitors = [
        (BYTETracker, "ByteTrack"),
        (OCSORT, "OC-SORT"),
        (StrongSORT, "StrongSORT"),
    ]

    for tracker_cls, name in competitors:
        try:
            result = run_boxmot_tracker(
                h5_path, camera, tracker_cls, tracker_name=name
            )
            results[name] = result
        except Exception as exc:
            logger.warning("Tracker %s failed: %s", name, exc)

    return results
