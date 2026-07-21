"""Tracker execution runners for OKSort and boxmot competitors."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adapters import obb_to_bbox, obb_to_bbox_batch, obb_to_cxcywha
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
    io_seconds: float = 0.0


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


def _resolve_detection_box_and_scale(
    det: dict,
) -> tuple[float, np.ndarray]:
    """Compute (scale, xyxy_bbox) for a single detection dict.

    Uses the bbox-native path (``scale = sqrt(bbox area)``) when the
    detection carries an axis-aligned ``bbox`` key (e.g. PoseTrack21,
    3D-POP). Falls back to the OBB-derived path (``scale =
    sqrt(obb_area)``) for AquaPose-style detections carrying
    ``obb_points``.

    Args:
        det: Detection dict with either a ``bbox`` key (axis-aligned
            [x1, y1, x2, y2]) or an ``obb_points`` key (4, 2 OBB corners).

    Returns:
        Tuple (scale, bbox_xyxy) where bbox_xyxy has shape (4,).
    """
    if "bbox" in det:
        x1, y1, x2, y2 = (float(v) for v in det["bbox"])
        area = max((x2 - x1) * (y2 - y1), 0.0)
        scale = float(np.sqrt(area)) or 1.0
        return scale, np.array([x1, y1, x2, y2], dtype=float)

    scale = float(np.sqrt(_obb_area(det["obb_points"])))
    if scale <= 0:
        scale = 1.0
    return scale, np.array(obb_to_bbox(det["obb_points"]), dtype=float)


def run_oksort(
    source: str | Path,
    seq_name: str,
    *,
    loader_module=None,
    n_keypoints: int | None = None,
    sigmas: np.ndarray | None = None,
    heading_indices: tuple[int, int] | None = None,
    **tracker_kwargs,
) -> TrackerResult:
    """Run OKSort tracker on a camera/sequence.

    Args:
        source: Path (or dataset root) passed through to the loader's
            ``iter_frames``. For AquaPose this is the HDF5 path; for
            other datasets (e.g. PoseTrack21) this is the dataset root.
        seq_name: Camera or sequence identifier string.
        loader_module: Module exposing ``iter_frames(source, seq_name)``.
            Defaults to ``benchmarks.loader`` (AquaPose) for backward
            compatibility.
        n_keypoints: Number of keypoints (K) for the tracked skeleton.
            Defaults to 6 (AquaPose fish skeleton) for backward
            compatibility when not provided.
        sigmas: Per-keypoint OKS sigma values, shape (K,).
        heading_indices: Tuple (idx_from, idx_to) for OCM heading vector.
        **tracker_kwargs: Additional kwargs passed to KeypointTracker.

    Returns:
        TrackerResult with per-frame tracking results and timing.
    """
    from oksort import Detection, KeypointTracker, TrackState

    resolved_n_keypoints = 6 if n_keypoints is None else n_keypoints
    tracker = KeypointTracker(
        n_keypoints=resolved_n_keypoints,
        sigmas=sigmas,
        heading_indices=heading_indices,
        **tracker_kwargs,
    )

    frames_iter = (
        iter_frames(source, seq_name)
        if loader_module is None
        else loader_module.iter_frames(source, seq_name)
    )

    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = {}

    start = time.perf_counter()
    for frame_num, dets in frames_iter:
        is_bbox_path = bool(dets) and "bbox" in dets[0]

        detections = []
        det_bboxes: list[np.ndarray] = []
        for det in dets:
            scale, bbox = _resolve_detection_box_and_scale(det)
            detections.append(
                Detection(
                    keypoints=det["keypoints"],
                    keypoint_conf=det["keypoint_conf"],
                    scale=scale,
                    det_confidence=det["det_confidence"],
                )
            )
            det_bboxes.append(bbox)

        tracks = tracker.update(detections)

        track_id_to_bbox: dict[int, np.ndarray] = {}
        if not is_bbox_path and det_bboxes:
            # OBB path: use OBB-derived bboxes (same source as GT) to
            # ensure fair IoU comparison. Keypoint-derived bboxes are too
            # thin for fish (spine-only keypoints) causing artificially
            # low IoU.
            for track in tracks:
                if track.state != TrackState.CONFIRMED:
                    continue
                # Find closest detection by keypoint distance
                best_dist = float("inf")
                best_bbox = _track_to_bbox(track.keypoints)
                for i, det_obj in enumerate(detections):
                    dist = float(np.sum((track.keypoints - det_obj.keypoints) ** 2))
                    if dist < best_dist:
                        best_dist = dist
                        best_bbox = det_bboxes[i]
                track_id_to_bbox[track.track_id] = best_bbox

        frame_tracks: list[tuple[int, np.ndarray]] = []
        for track in tracks:
            if track.state != TrackState.CONFIRMED:
                continue
            if is_bbox_path:
                # Locked decision: tracker-output boxes are keypoint-extent
                # for the bbox-native path (GT uses the provided box).
                bbox = _track_to_bbox(track.keypoints)
            else:
                bbox = track_id_to_bbox.get(
                    track.track_id, _track_to_bbox(track.keypoints)
                )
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
    video_path: str | Path | None = None,
    use_obb: bool = False,
) -> TrackerResult:
    """Run a boxmot tracker on a camera sequence.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier string.
        tracker_class: boxmot tracker class (e.g., ByteTrack).
        tracker_name: Display name for the tracker. Defaults to class name.
        tracker_kwargs: Additional kwargs for tracker construction.
        img_shape: (height, width) for the dummy image when no video provided.
        video_path: Path to video file for ReID-based trackers (e.g., StrongSort).
            If provided, real frames are read and passed to the tracker.
        use_obb: If True, pass oriented bounding boxes (cx, cy, w, h, angle,
            conf, cls) instead of axis-aligned bboxes.

    Returns:
        TrackerResult with per-frame tracking results and timing.
    """
    import cv2

    name = tracker_name or tracker_class.__name__
    tracker = tracker_class(**(tracker_kwargs or {}))

    # Build sorted list of (frame_num, dets) so we can read video sequentially
    frame_data = list(iter_frames(h5_path, camera))

    # Open video for sequential reading (frames read on-demand to avoid OOM)
    io_elapsed = 0.0
    cap = None
    video_cursor = 0
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Could not open video %s, using dummy images", video_path)
            cap = None

    dummy_img = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)

    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = {}

    start = time.perf_counter()
    for frame_num, dets in frame_data:
        # Read video frame on-demand (sequential read, skip unwanted frames)
        img = dummy_img
        if cap is not None:
            io_start = time.perf_counter()
            while video_cursor <= frame_num:
                ret, frame_img = cap.read()
                if not ret:
                    cap.release()
                    cap = None
                    break
                if video_cursor == frame_num:
                    img = frame_img
                video_cursor += 1
            io_elapsed += time.perf_counter() - io_start

        if not dets:
            per_frame_results[frame_num] = []
            continue

        obb_stack = np.stack([d["obb_points"] for d in dets])
        confs = np.array([d["det_confidence"] for d in dets])
        cls_ids = np.zeros(len(dets))

        if use_obb:
            angles = np.array([d["obb_angle"] for d in dets])
            obb_cxcywha = obb_to_cxcywha(obb_stack, angles)  # (N, 5)
            # boxmot OBB expects (N, 7): [cx, cy, w, h, angle, conf, cls]
            det_array = np.column_stack([obb_cxcywha, confs, cls_ids])
        else:
            bboxes_xyxy = obb_to_bbox_batch(obb_stack)  # (N, 4)
            # boxmot AABB expects (N, 6): [x1, y1, x2, y2, conf, cls]
            det_array = np.column_stack([bboxes_xyxy, confs, cls_ids])

        try:
            result = tracker.update(det_array, img)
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
                if use_obb:
                    # OBB output: [cx, cy, w, h, id, angle, conf, cls]
                    cx, cy, w, h = row[0], row[1], row[2], row[3]
                    bbox = np.array(
                        [
                            cx - w / 2,
                            cy - h / 2,
                            cx + w / 2,
                            cy + h / 2,
                        ]
                    )
                else:
                    bbox = row[:4].copy()
                frame_tracks.append((track_id, bbox))

        per_frame_results[frame_num] = frame_tracks

    elapsed = time.perf_counter() - start

    if cap is not None:
        cap.release()

    return TrackerResult(
        tracker_name=name,
        per_frame_results=per_frame_results,
        elapsed_seconds=elapsed,
        io_seconds=io_elapsed,
    )


def _find_video(video_dir: str | Path, camera: str) -> Path | None:
    """Find the video file matching a camera ID in a directory.

    Args:
        video_dir: Directory containing video files.
        camera: Camera identifier to match in filenames.

    Returns:
        Path to matching video file, or None.
    """
    video_dir = Path(video_dir)
    for vf in video_dir.iterdir():
        if vf.suffix in (".mp4", ".avi", ".mkv") and camera in vf.stem:
            return vf
    return None


def _get_torch_device() -> str:
    """Detect best available torch device.

    Returns:
        Device string ("cuda:0" or "cpu").
    """
    import torch

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            torch.zeros(1, device="cuda")
            return "cuda:0"
        except Exception:
            pass
    return "cpu"


def run_keysort(
    source: str | Path,
    seq_name: str,
    *,
    loader_module=None,
    n_keypoints: int | None = None,
    central_idx: int = 3,
    edges: list[tuple[int, int]] | None = None,
    **tracker_kwargs,
) -> TrackerResult:
    """Run KeySORT tracker on a camera/sequence.

    Uses a hierarchical Kalman filter with adaptive noise scaling and
    Euclidean keypoint distance for association.

    Args:
        source: Path (or dataset root) passed through to the loader's
            ``iter_frames``. For AquaPose this is the HDF5 path; for
            other datasets (e.g. PoseTrack21) this is the dataset root.
        seq_name: Camera or sequence identifier string.
        loader_module: Module exposing ``iter_frames(source, seq_name)``.
            Defaults to ``benchmarks.loader`` (AquaPose) for backward
            compatibility.
        n_keypoints: Number of keypoints (K) for the tracked skeleton.
            Defaults to 6 (AquaPose fish skeleton) for backward
            compatibility when not provided.
        central_idx: Index of the root/central keypoint in the skeleton hierarchy.
            Defaults to 3 (spine1 for AquaPose fish — body center, least
            occluded, minimises skeleton rank).
        edges: Skeleton edges as (parent_idx, child_idx) pairs. Defaults to
            a branching topology rooted at spine1 for the AquaPose 6-keypoint
            fish skeleton: snout(0), l_eye(1), r_eye(2), spine1(3), spine2(4),
            tail(5). Required (must be supplied explicitly) for any
            non-fish skeleton (n_keypoints != 6) since the fish topology
            cannot be silently reused.
        **tracker_kwargs: Additional kwargs passed to KeySortTracker.

    Returns:
        TrackerResult with per-frame tracking results and timing.

    Raises:
        ValueError: If n_keypoints != 6 and no edges/central_idx are
            supplied (skeleton topology must be provided explicitly for
            non-fish skeletons).
    """
    from baselines.keysort import KeySortTracker
    from oksort import Detection, TrackState

    resolved_n_keypoints = 6 if n_keypoints is None else n_keypoints

    if edges is None:
        if resolved_n_keypoints != 6:
            raise ValueError(
                "run_keysort requires an explicit `edges` skeleton topology "
                f"when n_keypoints != 6 (got n_keypoints={resolved_n_keypoints}); "
                "the default AquaPose fish topology cannot be reused for "
                "other skeletons."
            )
        # AquaPose 6-kp fish: snout(0), l_eye(1), r_eye(2), spine1(3),
        # spine2(4), tail(5). Linear skeleton, so the hierarchical tree
        # branches from spine1 in both directions:
        #   spine1(3) → r_eye(2) → l_eye(1) → snout(0)
        #   spine1(3) → spine2(4) → tail(5)
        edges = [(3, 2), (2, 1), (1, 0), (3, 4), (4, 5)]

    tracker = KeySortTracker(
        n_keypoints=resolved_n_keypoints,
        central_idx=central_idx,
        edges=edges,
        **tracker_kwargs,
    )

    frames_iter = (
        iter_frames(source, seq_name)
        if loader_module is None
        else loader_module.iter_frames(source, seq_name)
    )

    per_frame_results: dict[int, list[tuple[int, np.ndarray]]] = {}

    start = time.perf_counter()
    for frame_num, dets in frames_iter:
        is_bbox_path = bool(dets) and "bbox" in dets[0]

        detections = []
        det_bboxes: list[np.ndarray] = []
        for det in dets:
            scale, bbox = _resolve_detection_box_and_scale(det)
            detections.append(
                Detection(
                    keypoints=det["keypoints"],
                    keypoint_conf=det["keypoint_conf"],
                    scale=scale,
                    det_confidence=det["det_confidence"],
                )
            )
            det_bboxes.append(bbox)

        tracks = tracker.update(detections)

        track_id_to_bbox: dict[int, np.ndarray] = {}
        if not is_bbox_path and det_bboxes:
            # OBB path: use OBB-derived bboxes (same source as GT) to
            # ensure fair IoU comparison. Keypoint-derived bboxes are too
            # thin for fish (spine-only keypoints) causing artificially
            # low IoU.
            for track in tracks:
                if track.state != TrackState.CONFIRMED:
                    continue
                # Find closest detection by keypoint distance
                best_dist = float("inf")
                best_bbox = _track_to_bbox(track.keypoints)
                for i, det_obj in enumerate(detections):
                    dist = float(np.sum((track.keypoints - det_obj.keypoints) ** 2))
                    if dist < best_dist:
                        best_dist = dist
                        best_bbox = det_bboxes[i]
                track_id_to_bbox[track.track_id] = best_bbox

        frame_tracks: list[tuple[int, np.ndarray]] = []
        for track in tracks:
            if track.state != TrackState.CONFIRMED:
                continue
            if is_bbox_path:
                # Locked decision: tracker-output boxes are keypoint-extent
                # for the bbox-native path (GT uses the provided box).
                bbox = _track_to_bbox(track.keypoints)
            else:
                bbox = track_id_to_bbox.get(
                    track.track_id, _track_to_bbox(track.keypoints)
                )
            frame_tracks.append((track.track_id, bbox))

        per_frame_results[frame_num] = frame_tracks

    elapsed = time.perf_counter() - start

    return TrackerResult(
        tracker_name="KeySORT",
        per_frame_results=per_frame_results,
        elapsed_seconds=elapsed,
    )


def run_all_trackers(
    h5_path: str | Path,
    camera: str,
    *,
    oksort_kwargs: dict | None = None,
    keysort_kwargs: dict | None = None,
    video_dir: str | Path | None = None,
) -> dict[str, TrackerResult]:
    """Run OKSort, KeySORT, and all boxmot competitor trackers on a camera sequence.

    Runs each boxmot tracker in both AABB and OBB modes. The ReID-based
    tracker (BotSort with ReID) requires video frames.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier string.
        oksort_kwargs: Kwargs passed to run_oksort.
        keysort_kwargs: Kwargs passed to run_keysort.
        video_dir: Directory containing video files. Videos are matched to
            cameras by filename prefix (camera ID appears in filename).
            Required for ReID-based trackers.

    Returns:
        Dict mapping tracker name to TrackerResult.
    """
    results: dict[str, TrackerResult] = {}

    # Run OKSort
    oksort_kw = oksort_kwargs or {}
    results["OKSort"] = run_oksort(h5_path, camera, **oksort_kw)

    # Run KeySORT
    results["KeySORT"] = run_keysort(h5_path, camera, **(keysort_kwargs or {}))

    # Run boxmot competitors
    try:
        from boxmot import SFSORT, BotSort, ByteTrack, OcSort
    except ImportError:
        logger.warning(
            "boxmot not installed — skipping competitor trackers. "
            "Install with: pip install 'oksort[benchmark]'"
        )
        return results

    # Find video file for this camera
    video_path = None
    if video_dir is not None:
        video_path = _find_video(video_dir, camera)

    # Non-ReID trackers (no video/ReID needed)
    non_reid_trackers = [
        (ByteTrack, "ByteTrack", None),
        (OcSort, "OC-SORT", None),
        (SFSORT, "SFSORT", None),
    ]

    for tracker_cls, base_name, extra_kwargs in non_reid_trackers:
        name = base_name
        try:
            result = run_boxmot_tracker(
                h5_path,
                camera,
                tracker_cls,
                tracker_name=name,
                tracker_kwargs=extra_kwargs,
            )
            results[name] = result
        except Exception as exc:
            logger.warning("Tracker %s failed: %s", name, exc)

    # BotSort requires reid_weights/device/half at init even without ReID
    device = _get_torch_device()
    botsort_kwargs = {
        "reid_weights": Path("osnet_x0_25_msmt17.pt"),
        "device": device,
        "half": False,
        "with_reid": False,
    }
    try:
        result = run_boxmot_tracker(
            h5_path,
            camera,
            BotSort,
            tracker_name="BotSort",
            tracker_kwargs=botsort_kwargs,
        )
        results["BotSort"] = result
    except Exception as exc:
        logger.warning("Tracker BotSort failed: %s", exc)

    # BotSort with ReID (needs video frames)
    botsort_reid_kwargs = {
        "reid_weights": Path("osnet_x0_25_msmt17.pt"),
        "device": device,
        "half": False,
        "with_reid": True,
    }
    try:
        result = run_boxmot_tracker(
            h5_path,
            camera,
            BotSort,
            tracker_name="BotSort-ReID",
            tracker_kwargs=botsort_reid_kwargs,
            video_path=video_path,
        )
        results["BotSort-ReID"] = result
    except Exception as exc:
        logger.warning("Tracker BotSort-ReID failed: %s", exc)

    # StrongSORT (ReID, needs video frames)
    try:
        from boxmot import StrongSort

        result = run_boxmot_tracker(
            h5_path,
            camera,
            StrongSort,
            tracker_name="StrongSORT",
            tracker_kwargs={
                "reid_weights": Path("osnet_x0_25_msmt17.pt"),
                "device": device,
                "half": False,
            },
            video_path=video_path,
        )
        results["StrongSORT"] = result
    except Exception as exc:
        logger.warning("Tracker StrongSORT failed: %s", exc)

    return results
