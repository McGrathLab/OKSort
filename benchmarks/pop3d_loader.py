"""3D-POP per-camera 2D keypoint loading (K=9 pigeon skeleton).

Mirrors the shape of ``benchmarks.posetrack_loader``/``benchmarks.loader``
(``SequenceInfo`` + ``load_sequences()`` + ``iter_frames()``) so
``runners.py``/``evaluate.py`` extend to a third dataset without forking.
Parses 3D-POP's per-camera wide-format CSVs directly: ``Dataset/
Pop3DMetadata.csv`` maps ``Sequence`` -> ``IndividualNum`` (group size) ->
``Subjects`` (semicolon-separated bird IDs), and each sequence directory's
``Annotation/{Sequence}-Cam{N}-{Keypoint2D,BBox}.csv`` pair carries the
per-bird keypoint/box columns for one of 4 synchronized camera views.

RESOLVE ON DOWNLOAD -- the raw 3D-POP dataset is not downloaded on this
machine (per STATE.md). This loader is validated against a synthetic
fixture only (see tests/unit/test_pop3d_loader.py). The following are
honestly flagged as open questions to confirm/adjust the first time a real
``*-Keypoint2D.csv`` is opened (per RESEARCH.md "Open Questions"):

1. Body-keypoint column prefix ("bd_" vs. something else) for
   leftShoulder/rightShoulder/topKeel/bottomKeel/tail. MITIGATION: this
   loader matches columns by name SUFFIX (``endswith``), never a
   hardcoded full/prefixed column name -- works regardless of the actual
   prefix (proven by test_prefix_independence).
2. Frame numbering: 0-indexed contiguous vs. gaps. DEFAULT: yield EVERY
   frame row present in the CSV (dense), with a +1 remap to 1-indexed;
   treat NaN keypoints as conf=0.0 rather than dropping frames (3D-POP is
   assumed "always labeled, sometimes NaN", unlike PoseTrack21's
   sparse-labeled frames).
3. Occlusion vs. NaN: no separate occlusion flag is known to exist.
   DEFAULT: NaN/non-finite coordinates -> conf=0.0 at a safe (0.0, 0.0)
   coordinate. Clearly out-of-bounds coordinates are NOT auto-zeroed
   without a real-data distribution check.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Exact 9-keypoint set/order (head-derived first, then body-derived).
# "beak" and "nose" are two DISTINCT keypoints -- do not merge (see
# RESEARCH.md Pitfall 5).
POP3D_KEYPOINT_NAMES = [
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
N_KEYPOINTS = 9

# Multi-individual group sizes considered for meaningful MOT (locked
# decision in 04-CONTEXT.md); single-bird (1) sequences are excluded by
# default.
_MULTI_BIRD_GROUP_SIZES = {2, 5, 10}
_MAX_CAMERAS = 4


@dataclass(frozen=True)
class SequenceInfo:
    """Metadata for a single 3D-POP (Sequence, CamN) 2D sequence.

    Args:
        name: Sequence key, formatted as ``f"{Sequence}_Cam{N}"``.
        n_detections: Total number of per-frame detection rows.
        n_frames: Number of frames present in the CSV for this sequence.
        frame_range: (min_frame, max_frame) tuple over mapped (1-indexed)
            frame numbers.
        unique_gt_ids: Sorted list of enumerated bird track ids (1..M).
        frame_map: Mapping ``{raw_frame + 1: contiguous_index}``, robust
            to gaps in the raw CSV frame numbering (Open Question 2).
    """

    name: str
    n_detections: int
    n_frames: int
    frame_range: tuple[int, int]
    unique_gt_ids: list[int]
    frame_map: dict[int, int] = field(repr=False)


def _read_metadata(root: Path):
    """Read Dataset/Pop3DMetadata.csv, raising if the root doesn't exist."""
    import pandas as pd

    meta_path = root / "Dataset" / "Pop3DMetadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"3D-POP metadata not found: {meta_path}")
    return pd.read_csv(meta_path)


def _multibird_metadata_rows(root: Path):
    """Metadata rows filtered to multi-bird groups (IndividualNum in {2,5,10})."""
    df = _read_metadata(root)
    return df[df["IndividualNum"].isin(_MULTI_BIRD_GROUP_SIZES)]


def _split_seq_name(seq_name: str) -> tuple[str, int]:
    """Split a ``f"{Sequence}_Cam{N}"`` sequence key into (Sequence, N)."""
    if "_Cam" not in seq_name:
        raise KeyError(f"Malformed 3D-POP sequence name: {seq_name!r}")
    sequence_name, _, cam_part = seq_name.rpartition("_Cam")
    try:
        cam_num = int(cam_part)
    except ValueError as exc:
        raise KeyError(f"Malformed 3D-POP sequence name: {seq_name!r}") from exc
    return sequence_name, cam_num


def _csv_paths(root: Path, sequence_name: str, cam_num: int) -> tuple[Path, Path]:
    """Resolve the Keypoint2D + BBox CSV paths for a (Sequence, CamN) pair."""
    ann_dir = root / sequence_name / "Annotation"
    kp_path = ann_dir / f"{sequence_name}-Cam{cam_num}-Keypoint2D.csv"
    bbox_path = ann_dir / f"{sequence_name}-Cam{cam_num}-BBox.csv"
    return kp_path, bbox_path


def _find_metadata_row(root: Path, sequence_name: str):
    """Find the multi-bird metadata row matching ``sequence_name``, or None."""
    df = _multibird_metadata_rows(root)
    matches = df[df["Sequence"].astype(str) == sequence_name]
    if matches.empty:
        return None
    return matches.iloc[0]


def _find_col(columns, bird: str, suffix: str) -> str | None:
    """Find the column for ``bird`` matching ``suffix`` by name SUFFIX.

    Matches by ``startswith(bird + "_")`` AND ``endswith(suffix)`` --
    robust to the unverified body-keypoint prefix (Open Question 1),
    mirroring the official 3D-POP reader's own column-selection idiom.
    """
    prefix = f"{bird}_"
    for col in columns:
        if col.startswith(prefix) and col.endswith(suffix):
            return col
    return None


def _row_keypoints(row, columns, bird: str) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (9, 2) keypoint coords + (9,) conf array for one bird/row."""
    coords = np.zeros((N_KEYPOINTS, 2), dtype=float)
    conf = np.zeros(N_KEYPOINTS, dtype=float)

    for i, name in enumerate(POP3D_KEYPOINT_NAMES):
        col_x = _find_col(columns, bird, f"{name}_x")
        col_y = _find_col(columns, bird, f"{name}_y")
        if col_x is None or col_y is None:
            continue
        x = float(row[col_x])
        y = float(row[col_y])
        if np.isfinite(x) and np.isfinite(y):
            coords[i, 0] = x
            coords[i, 1] = y
            conf[i] = 1.0

    return coords, conf


def _row_bbox(row, columns, bird: str) -> np.ndarray | None:
    """Extract [x1, y1, x2, y2] bbox for one bird/row from the BBox CSV.

    Returns None if any of the 4 required columns are missing or the
    values are non-finite (NaN).
    """
    col_x = _find_col(columns, bird, "BBox_x")
    col_y = _find_col(columns, bird, "BBox_y")
    col_w = _find_col(columns, bird, "BBox_w")
    col_h = _find_col(columns, bird, "BBox_h")
    if col_x is None or col_y is None or col_w is None or col_h is None:
        return None

    x = float(row[col_x])
    y = float(row[col_y])
    w = float(row[col_w])
    h = float(row[col_h])
    if not all(np.isfinite(v) for v in (x, y, w, h)):
        return None

    return np.array([x, y, x + w, y + h], dtype=float)


def _iter_raw_frames(
    kp_path: Path, bbox_path: Path, subjects: list[str]
) -> Iterator[tuple[int, list[dict]]]:
    """Yield (mapped_frame_number, detections) for one CSV pair.

    ``mapped_frame_number`` is ``raw_frame + 1`` (Open Question 2 default:
    dense, every present frame row yielded). ``gt_track_id`` sources
    exclusively from the metadata's Subjects order (stable string -> int
    enumeration), never re-derived by tracking.
    """
    import pandas as pd

    kp_df = pd.read_csv(kp_path)
    bbox_df = pd.read_csv(bbox_path)
    kp_columns = list(kp_df.columns)
    bbox_columns = list(bbox_df.columns)

    bbox_by_frame = {int(r["frame"]): r for _, r in bbox_df.iterrows()}
    id_map = {bird: idx + 1 for idx, bird in enumerate(subjects)}

    raw_frames = sorted({int(f) for f in kp_df["frame"]})
    for raw_frame in raw_frames:
        frame_rows = kp_df[kp_df["frame"] == raw_frame]
        if frame_rows.empty:
            continue
        kp_row = frame_rows.iloc[0]
        bbox_row = bbox_by_frame.get(raw_frame)

        detections: list[dict] = []
        for bird in subjects:
            coords, conf = _row_keypoints(kp_row, kp_columns, bird)
            bbox = (
                _row_bbox(bbox_row, bbox_columns, bird)
                if bbox_row is not None
                else None
            )

            has_keypoints = bool(conf.any())
            if bbox is None and not has_keypoints:
                # Bird entirely absent (NaN keypoints AND NaN/missing
                # bbox) this frame -- drop it, but keep the frame if
                # any other bird is present.
                continue
            if bbox is None:
                bbox = np.zeros(4, dtype=float)

            detections.append(
                {
                    "keypoints": coords,
                    "keypoint_conf": conf,
                    "bbox": bbox,
                    "det_confidence": 1.0,
                    "gt_track_id": id_map[bird],
                }
            )

        yield raw_frame + 1, detections


def load_sequences(root: str | Path) -> dict[str, SequenceInfo]:
    """Load sequence metadata for all 3D-POP multi-bird camera sequences.

    Each of the 4 synchronized camera views is exposed as a separate 2D
    sequence, keyed ``f"{Sequence}_Cam{N}"``. Single-bird (IndividualNum
    == 1) metadata rows are excluded (locked decision -- multi-individual
    groups only).

    Args:
        root: Path to the 3D-POP dataset root (containing ``Dataset/`` and
            per-sequence directories).

    Returns:
        Dict mapping sequence key to SequenceInfo.

    Raises:
        FileNotFoundError: If root or its metadata CSV does not exist.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"3D-POP root not found: {root}")

    meta = _multibird_metadata_rows(root)
    sequences: dict[str, SequenceInfo] = {}

    for _, row in meta.iterrows():
        sequence_name = str(row["Sequence"])
        subjects = str(row["Subjects"]).split(";")

        for cam_num in range(1, _MAX_CAMERAS + 1):
            kp_path, bbox_path = _csv_paths(root, sequence_name, cam_num)
            if not (kp_path.exists() and bbox_path.exists()):
                continue

            seq_key = f"{sequence_name}_Cam{cam_num}"
            frames_and_dets = list(_iter_raw_frames(kp_path, bbox_path, subjects))
            frame_numbers = [f for f, _dets in frames_and_dets]
            frame_map = {f: idx + 1 for idx, f in enumerate(frame_numbers)}
            n_detections = sum(len(dets) for _f, dets in frames_and_dets)
            frame_range = (
                (frame_numbers[0], frame_numbers[-1]) if frame_numbers else (0, 0)
            )

            sequences[seq_key] = SequenceInfo(
                name=seq_key,
                n_detections=n_detections,
                n_frames=len(frame_numbers),
                frame_range=frame_range,
                unique_gt_ids=list(range(1, len(subjects) + 1)),
                frame_map=frame_map,
            )

    return sequences


def iter_frames(root: str | Path, seq_name: str) -> Iterator[tuple[int, list[dict]]]:
    """Iterate per-frame detections for a 3D-POP (Sequence, CamN) sequence.

    Yields every frame row present in the CSV (dense; Open Question 2
    default), frame numbers +1 remapped to 1-indexed. Each detection is a
    dict with keys: keypoints, keypoint_conf, bbox, det_confidence,
    gt_track_id.

    Args:
        root: Path to the 3D-POP dataset root.
        seq_name: Sequence key, formatted as ``f"{Sequence}_Cam{N}"``.

    Yields:
        Tuples of (frame_number, list_of_detection_dicts).

    Raises:
        FileNotFoundError: If root does not exist.
        KeyError: If seq_name is not found under root (either malformed,
            not a multi-bird sequence, or the CSV pair is missing).
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"3D-POP root not found: {root}")

    sequence_name, cam_num = _split_seq_name(seq_name)

    row = _find_metadata_row(root, sequence_name)
    if row is None:
        raise KeyError(f"Sequence '{seq_name}' not found under {root}")

    kp_path, bbox_path = _csv_paths(root, sequence_name, cam_num)
    if not (kp_path.exists() and bbox_path.exists()):
        raise KeyError(f"Sequence '{seq_name}' not found under {root}")

    subjects = str(row["Subjects"]).split(";")
    yield from _iter_raw_frames(kp_path, bbox_path, subjects)
