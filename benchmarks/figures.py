"""Figure generation and CSV export for benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .evaluate import BenchmarkResults
from .runners import TrackerResult

matplotlib.use("Agg")


def _apply_style() -> None:
    """Apply clean academic matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.3,
        "grid.color": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "figure.dpi": 150,
    })


def save_figure_with_csv(
    fig: Figure,
    data: dict[str, list],
    output_path: Path,
    csv_path: Path | None = None,
) -> tuple[Path, Path]:
    """Save a matplotlib figure as PNG and companion CSV.

    Args:
        fig: Matplotlib figure to save.
        data: Dict of column_name -> column_values for the CSV.
        output_path: Path for the PNG file.
        csv_path: Path for the CSV file. Defaults to same name as
            output_path with .csv extension.

    Returns:
        Tuple of (figure_path, csv_path).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if csv_path is None:
        csv_path = output_path.with_suffix(".csv")

    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Write CSV
    headers = list(data.keys())
    n_rows = max(len(v) for v in data.values()) if data else 0

    lines = [",".join(headers)]
    for i in range(n_rows):
        row = []
        for key in headers:
            values = data[key]
            if i < len(values):
                val = values[i]
                row.append(str(val))
            else:
                row.append("")
        lines.append(",".join(row))

    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return output_path, csv_path


def plot_metrics_bar(
    results: BenchmarkResults,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Plot grouped bar chart of HOTA, MOTA, IDF1 per tracker.

    Args:
        results: BenchmarkResults with aggregated metrics.
        output_dir: Directory for output files.

    Returns:
        Tuple of (figure_path, csv_path).
    """
    _apply_style()

    tracker_names = [t.tracker_name for t in results.trackers]
    metric_names = ["HOTA", "MOTA", "IDF1"]

    values = {
        metric: [t.aggregated.get(metric, 0.0) for t in results.trackers]
        for metric in metric_names
    }

    x = np.arange(len(tracker_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, metric in enumerate(metric_names):
        ax.bar(x + i * width, values[metric], width, label=metric)

    ax.set_xlabel("Tracker")
    ax.set_ylabel("Score")
    ax.set_title("Tracking Metrics Comparison")
    ax.set_xticks(x + width)
    ax.set_xticklabels(tracker_names)
    ax.legend()
    ax.set_ylim(0, 1.05)

    output_path = Path(output_dir) / "metrics_comparison.png"

    csv_data: dict[str, list] = {"tracker": tracker_names}
    for metric in metric_names:
        csv_data[metric] = [f"{v:.4f}" for v in values[metric]]

    return save_figure_with_csv(fig, csv_data, output_path)


def plot_timing_bar(
    results: BenchmarkResults,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Plot bar chart of wall-clock time per tracker.

    Args:
        results: BenchmarkResults with timing data.
        output_dir: Directory for output files.

    Returns:
        Tuple of (figure_path, csv_path).
    """
    _apply_style()

    tracker_names = [t.tracker_name for t in results.trackers]
    times = [t.elapsed_seconds for t in results.trackers]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(tracker_names, times, color="#4878CF")
    ax.set_xlabel("Tracker")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Tracker Runtime Comparison")

    output_path = Path(output_dir) / "timing_comparison.png"
    csv_data = {
        "tracker": tracker_names,
        "elapsed_seconds": [f"{t:.3f}" for t in times],
    }

    return save_figure_with_csv(fig, csv_data, output_path)


def plot_frame_comparison(
    h5_path: str | Path,
    camera: str,
    tracker_results: dict[str, TrackerResult],
    frame_range: tuple[int, int],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Plot side-by-side tracker bounding boxes for a frame range.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        camera: Camera identifier.
        tracker_results: Maps tracker name to TrackerResult.
        frame_range: (start_frame, end_frame) inclusive.
        output_dir: Directory for output files.

    Returns:
        Tuple of (figure_path, csv_path).
    """
    from .loader import iter_frames

    _apply_style()

    tracker_names = sorted(tracker_results.keys())
    start_frame, end_frame = frame_range

    # Collect GT OBBs and tracker bboxes for the frame range
    gt_data: dict[int, list[dict]] = {}
    for frame_num, dets in iter_frames(h5_path, camera):
        if start_frame <= frame_num <= end_frame:
            gt_data[frame_num] = dets

    if not gt_data:
        # Empty result
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data in frame range", ha="center", va="center")
        output_path = Path(output_dir) / "frame_comparison.png"
        return save_figure_with_csv(fig, {}, output_path)

    # Use first frame for single-frame visualization
    frame_num = sorted(gt_data.keys())[0]
    dets = gt_data[frame_num]

    n_trackers = len(tracker_names)
    fig, axes = plt.subplots(1, max(n_trackers, 1), figsize=(6 * n_trackers, 5))
    if n_trackers == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, 20))

    csv_rows: dict[str, list] = {
        "frame": [],
        "tracker": [],
        "track_id": [],
        "x1": [],
        "y1": [],
        "x2": [],
        "y2": [],
    }

    for ax_idx, tracker_name in enumerate(tracker_names):
        ax = axes[ax_idx]
        ax.set_title(f"{tracker_name} (frame {frame_num})")
        ax.set_aspect("equal")
        ax.invert_yaxis()

        # Draw GT OBBs in gray dashed
        for det in dets:
            if det["gt_fish_id"] == -1:
                continue
            obb = det["obb_points"]
            polygon = plt.Polygon(
                obb, fill=False, edgecolor="gray", linestyle="--", linewidth=1
            )
            ax.add_patch(polygon)

        # Draw tracker bboxes
        result = tracker_results[tracker_name]
        if frame_num in result.per_frame_results:
            for track_id, bbox in result.per_frame_results[frame_num]:
                color = colors[track_id % len(colors)]
                x1, y1, x2, y2 = bbox
                rect = plt.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor=color,
                    linewidth=2,
                )
                ax.add_patch(rect)
                ax.text(
                    x1,
                    y1 - 2,
                    str(track_id),
                    fontsize=8,
                    color=color,
                    fontweight="bold",
                )

                csv_rows["frame"].append(str(frame_num))
                csv_rows["tracker"].append(tracker_name)
                csv_rows["track_id"].append(str(track_id))
                csv_rows["x1"].append(f"{x1:.2f}")
                csv_rows["y1"].append(f"{y1:.2f}")
                csv_rows["x2"].append(f"{x2:.2f}")
                csv_rows["y2"].append(f"{y2:.2f}")

        ax.autoscale()

    fig.suptitle(f"Tracker Comparison — {camera}, Frame {frame_num}")
    fig.tight_layout()

    output_path = Path(output_dir) / "frame_comparison.png"
    return save_figure_with_csv(fig, csv_rows, output_path)


def plot_all(
    results: BenchmarkResults,
    h5_path: str | Path,
    tracker_results: dict[str, dict[str, TrackerResult]],
    output_dir: Path,
    viz_camera: str | None = None,
    viz_frames: tuple[int, int] | None = None,
) -> list[Path]:
    """Generate all benchmark figures.

    Args:
        results: BenchmarkResults from evaluate_trackers.
        h5_path: Path to the AquaPose HDF5 file.
        tracker_results: Nested dict: tracker_name -> camera -> TrackerResult.
        output_dir: Directory for output files.
        viz_camera: Camera for frame comparison. None to skip.
        viz_frames: Frame range for frame comparison.

    Returns:
        List of all generated file paths (PNG + CSV).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_paths: list[Path] = []

    fig_path, csv_path = plot_metrics_bar(results, output_dir)
    all_paths.extend([fig_path, csv_path])

    fig_path, csv_path = plot_timing_bar(results, output_dir)
    all_paths.extend([fig_path, csv_path])

    if viz_camera and viz_frames:
        # Build per-camera tracker results for the viz camera
        cam_results = {}
        for tname, cams in tracker_results.items():
            if viz_camera in cams:
                cam_results[tname] = cams[viz_camera]

        if cam_results:
            fig_path, csv_path = plot_frame_comparison(
                h5_path, viz_camera, cam_results, viz_frames, output_dir
            )
            all_paths.extend([fig_path, csv_path])

    return all_paths
