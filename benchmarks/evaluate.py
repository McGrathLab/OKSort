"""TrackEval wrapper for HOTA/MOTA/IDF1 metric computation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import write_mot_gt, write_mot_tracker, write_seqinfo
from .loader import iter_frames, load_sequences
from .runners import TrackerResult

logger = logging.getLogger(__name__)


@dataclass
class CameraMetrics:
    """Per-camera tracking metrics for a single tracker.

    Args:
        camera: Camera identifier string.
        metrics: Dict with keys "HOTA", "MOTA", "IDF1" mapped to float values.
    """

    camera: str
    metrics: dict[str, float]


@dataclass
class TrackerMetrics:
    """Aggregated tracking metrics for a single tracker.

    Args:
        tracker_name: Name of the tracker.
        per_camera: List of per-camera metric results.
        aggregated: Mean metrics across all cameras.
        elapsed_seconds: Total wall-clock execution time.
    """

    tracker_name: str
    per_camera: list[CameraMetrics]
    aggregated: dict[str, float]
    elapsed_seconds: float


@dataclass
class BenchmarkResults:
    """Complete benchmark results across all trackers and cameras.

    Args:
        trackers: List of per-tracker metric results.
        cameras: List of camera names used in the benchmark.
    """

    trackers: list[TrackerMetrics]
    cameras: list[str]


def prepare_mot_directory_generic(
    output_dir: Path,
    sequences: dict[str, Any],
    cameras: list[str],
    *,
    iter_frames_fn: Callable[[str], Iterator[tuple[int, list[dict]]]],
    gt_writer: Callable[
        [Path, str, Iterator[tuple[int, list[dict]]], dict[int, int]], Path
    ] = write_mot_gt,
    img_width: int = 1920,
    img_height: int = 1080,
) -> tuple[Path, dict[str, dict[int, int]]]:
    """Create MOTChallenge directory structure with GT files (generic).

    Dataset-agnostic core of :func:`prepare_mot_directory`: accepts a
    ``sequences`` dict (mapping name -> object with a ``.frame_map``
    attribute, e.g. the ``SequenceInfo`` shape shared by
    ``benchmarks.loader``/``benchmarks.posetrack_loader``) plus a callable
    that produces a frames iterator for a given sequence name, instead of
    a hardcoded ``h5_path``. This foreshadows Phase 7's unified
    cross-dataset evaluation form.

    Args:
        output_dir: Root directory for benchmark output.
        sequences: Dict mapping sequence name to a SequenceInfo-shaped
            object exposing ``.frame_map``.
        cameras: List of sequence names to include.
        iter_frames_fn: Callable taking a sequence name and returning a
            frames iterator (e.g. ``lambda seq: posetrack_loader.iter_frames(root, seq)``).
        gt_writer: GT file writer callable, ``(output_dir, seq_name,
            frames_iter, frame_map) -> Path``. Defaults to
            :func:`write_mot_gt` (AquaPose OBB-keyed detections); pass
            :func:`write_mot_gt_bbox` for bbox-native detections.
        img_width: Image width in pixels for seqinfo.ini.
        img_height: Image height in pixels for seqinfo.ini.

    Returns:
        Tuple of (benchmark_root, frame_maps) where frame_maps maps
        sequence name to its frame_map dict.
    """
    benchmark_root = Path(output_dir) / "mot_eval"
    benchmark_root.mkdir(parents=True, exist_ok=True)

    frame_maps: dict[str, dict[int, int]] = {}

    for seq_name in cameras:
        if seq_name not in sequences:
            logger.warning("Sequence %s not found, skipping", seq_name)
            continue

        seq_info = sequences[seq_name]
        frame_maps[seq_name] = seq_info.frame_map

        gt_writer(
            benchmark_root,
            seq_name,
            iter_frames_fn(seq_name),
            seq_info.frame_map,
        )

        seq_length = max(seq_info.frame_map.values()) if seq_info.frame_map else 0
        write_seqinfo(
            benchmark_root,
            seq_name,
            seq_info.frame_map,
            img_width=img_width,
            img_height=img_height,
            seq_length=seq_length,
        )

    return benchmark_root, frame_maps


def prepare_mot_directory(
    output_dir: Path,
    h5_path: str | Path,
    cameras: list[str],
) -> tuple[Path, dict[str, dict[int, int]]]:
    """Create MOTChallenge directory structure with GT files.

    Args:
        output_dir: Root directory for benchmark output.
        h5_path: Path to the AquaPose HDF5 file.
        cameras: List of camera names to include.

    Returns:
        Tuple of (benchmark_root, frame_maps) where frame_maps maps
        camera name to its frame_map dict.
    """
    sequences = load_sequences(h5_path)
    return prepare_mot_directory_generic(
        output_dir,
        sequences,
        cameras,
        iter_frames_fn=lambda camera: iter_frames(h5_path, camera),
        gt_writer=write_mot_gt,
    )


def write_tracker_results(
    benchmark_root: Path,
    tracker_name: str,
    cameras: list[str],
    tracker_results: dict[str, TrackerResult],
    frame_maps: dict[str, dict[int, int]],
) -> None:
    """Write tracker output files in MOTChallenge format.

    Args:
        benchmark_root: Root of the MOTChallenge directory structure.
        tracker_name: Name of the tracker.
        cameras: List of camera names.
        tracker_results: Maps camera name to TrackerResult.
        frame_maps: Maps camera name to frame_map dict.
    """
    for camera in cameras:
        if camera not in tracker_results or camera not in frame_maps:
            continue

        result = tracker_results[camera]
        write_mot_tracker(
            benchmark_root,
            camera,
            tracker_name,
            result.per_frame_results,
            frame_maps[camera],
        )


def _write_seqmap(benchmark_root: Path, cameras: list[str]) -> Path:
    """Write a seqmap file listing all sequences.

    Args:
        benchmark_root: Root of the MOTChallenge directory structure.
        cameras: List of camera/sequence names.

    Returns:
        Path to the seqmap file.
    """
    seqmap_dir = benchmark_root / "gt" / "mot_challenge" / "seqmaps"
    seqmap_dir.mkdir(parents=True, exist_ok=True)
    seqmap_path = seqmap_dir / "train.txt"

    lines = ["name\n"] + [f"{cam}\n" for cam in cameras]
    seqmap_path.write_text("".join(lines), encoding="utf-8")
    return seqmap_path


def run_trackeval(
    benchmark_root: Path,
    cameras: list[str],
    tracker_names: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """Run TrackEval and extract HOTA, MOTA, IDF1 metrics.

    Args:
        benchmark_root: Root of the MOTChallenge directory structure.
        cameras: List of camera/sequence names.
        tracker_names: List of tracker names to evaluate.

    Returns:
        Nested dict: tracker_name -> camera -> {"HOTA": float, "MOTA": float, "IDF1": float}.
    """
    import numpy as np
    import trackeval

    # Compatibility shim: TrackEval (last released 2022) uses the
    # `np.float`/`np.bool`/`np.int`/`np.object` aliases removed in
    # NumPy >=1.24. Restore them for the duration of this call rather
    # than pinning an old NumPy.
    for _name, _builtin in {"float": float, "bool": bool, "int": int}.items():
        try:
            getattr(np, _name)
        except AttributeError:
            setattr(np, _name, _builtin)

    _write_seqmap(benchmark_root, cameras)

    # Resolve to absolute paths for TrackEval
    benchmark_root = Path(benchmark_root).resolve()

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["USE_PARALLEL"] = False
    eval_config["PRINT_RESULTS"] = False
    eval_config["PRINT_CONFIG"] = False
    eval_config["LOG_ON_ERROR"] = str(benchmark_root / "trackeval_error.log")

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config["GT_FOLDER"] = str(benchmark_root / "gt" / "mot_challenge")
    dataset_config["TRACKERS_FOLDER"] = str(
        benchmark_root / "trackers" / "mot_challenge"
    )
    dataset_config["SEQMAP_FILE"] = str(
        benchmark_root / "gt" / "mot_challenge" / "seqmaps" / "train.txt"
    )
    dataset_config["TRACKERS_TO_EVAL"] = tracker_names
    dataset_config["SPLIT_TO_EVAL"] = "train"
    dataset_config["BENCHMARK"] = ""
    dataset_config["SKIP_SPLIT_FOL"] = True
    dataset_config["OUTPUT_FOLDER"] = str(benchmark_root / "trackeval_output")

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics_list = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity(),
    ]

    output_res, _ = evaluator.evaluate(dataset_list, metrics_list)

    # Extract metrics from TrackEval output
    results: dict[str, dict[str, dict[str, float]]] = {}

    dataset_key = next(iter(output_res.keys()))
    for tracker_name in tracker_names:
        results[tracker_name] = {}
        tracker_data = output_res[dataset_key].get(tracker_name, {})

        for camera in cameras:
            seq_key = camera
            if seq_key not in tracker_data:
                continue

            seq_data = tracker_data[seq_key]

            # TrackEval nests results under class name (e.g., "pedestrian")
            cls_key = next(iter(seq_data.keys()))
            cls_data = seq_data[cls_key]

            hota = float(cls_data["HOTA"]["HOTA"].mean())
            mota = float(cls_data["CLEAR"]["MOTA"])
            idf1 = float(cls_data["Identity"]["IDF1"])

            results[tracker_name][camera] = {
                "HOTA": hota,
                "MOTA": mota,
                "IDF1": idf1,
            }

    return results


def evaluate_trackers(
    h5_path: str | Path,
    cameras: list[str],
    tracker_results: dict[str, dict[str, TrackerResult]],
    output_dir: str | Path = "benchmarks/results",
) -> BenchmarkResults:
    """Run full benchmark evaluation pipeline.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        cameras: List of camera names to evaluate.
        tracker_results: Nested dict: tracker_name -> camera -> TrackerResult.
        output_dir: Output directory for MOTChallenge files and results.

    Returns:
        BenchmarkResults with per-camera and aggregated metrics.
    """
    output_dir = Path(output_dir)
    benchmark_root, frame_maps = prepare_mot_directory(output_dir, h5_path, cameras)

    tracker_names = list(tracker_results.keys())

    # Write all tracker results
    for tracker_name, cam_results in tracker_results.items():
        write_tracker_results(
            benchmark_root, tracker_name, cameras, cam_results, frame_maps
        )

    # Run TrackEval
    raw_metrics = run_trackeval(benchmark_root, cameras, tracker_names)

    # Build BenchmarkResults
    tracker_metrics_list: list[TrackerMetrics] = []

    for tracker_name in tracker_names:
        per_camera: list[CameraMetrics] = []
        elapsed = 0.0

        for camera in cameras:
            if camera in raw_metrics.get(tracker_name, {}):
                per_camera.append(
                    CameraMetrics(
                        camera=camera,
                        metrics=raw_metrics[tracker_name][camera],
                    )
                )
            # Sum elapsed time from all cameras
            if camera in tracker_results.get(tracker_name, {}):
                elapsed += tracker_results[tracker_name][camera].elapsed_seconds

        # Aggregate: mean across cameras
        if per_camera:
            metric_keys = ["HOTA", "MOTA", "IDF1"]
            aggregated = {}
            for key in metric_keys:
                values = [cm.metrics[key] for cm in per_camera if key in cm.metrics]
                aggregated[key] = sum(values) / len(values) if values else 0.0
        else:
            aggregated = {"HOTA": 0.0, "MOTA": 0.0, "IDF1": 0.0}

        tracker_metrics_list.append(
            TrackerMetrics(
                tracker_name=tracker_name,
                per_camera=per_camera,
                aggregated=aggregated,
                elapsed_seconds=elapsed,
            )
        )

    return BenchmarkResults(trackers=tracker_metrics_list, cameras=cameras)
