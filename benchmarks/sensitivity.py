"""Sigma sensitivity analysis for OKSort benchmark."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

AQUAPOSE_SIGMAS: np.ndarray = np.array([0.08, 0.06, 0.04, 0.04, 0.05, 0.07])
"""AquaPose-tuned per-keypoint sigma values for 6-keypoint fish skeleton."""

AQUAPOSE_KEYPOINT_NAMES: list[str] = [
    "snout",
    "l_eye",
    "r_eye",
    "spine1",
    "spine2",
    "tail",
]
"""Approximate names for the 6 AquaPose fish keypoints."""


@dataclass
class SensitivityResults:
    """Results from sigma sensitivity analysis.

    Args:
        configs: Maps config name to sigma array.
        hota_scores: Maps config name to aggregated HOTA score.
        per_camera: Maps config name to dict of camera -> HOTA score.
    """

    configs: dict[str, np.ndarray] = field(default_factory=dict)
    hota_scores: dict[str, float] = field(default_factory=dict)
    per_camera: dict[str, dict[str, float]] = field(default_factory=dict)


def build_sigma_configs(
    baseline_sigmas: np.ndarray | None = None,
    n_keypoints: int = 6,
    leave_out_value: float = 1.0,
) -> dict[str, np.ndarray]:
    """Build sigma configurations for leave-one-out sensitivity analysis.

    Args:
        baseline_sigmas: Baseline per-keypoint sigmas. Defaults to
            AQUAPOSE_SIGMAS.
        n_keypoints: Number of keypoints.
        leave_out_value: Sigma value for the "left out" keypoint
            (effectively ignoring it).

    Returns:
        Ordered dict mapping config name to sigma array. Includes
        "uniform" (all 0.05), "tuned" (baseline), and one leave-out
        config per keypoint.
    """
    if baseline_sigmas is None:
        baseline_sigmas = AQUAPOSE_SIGMAS.copy()

    configs: dict[str, np.ndarray] = {}

    # Uniform baseline
    configs["uniform"] = np.full(n_keypoints, 0.05)

    # Tuned baseline
    configs["tuned"] = baseline_sigmas.copy()

    # Leave-one-out configs
    names = (
        AQUAPOSE_KEYPOINT_NAMES
        if n_keypoints == len(AQUAPOSE_KEYPOINT_NAMES)
        else [f"kp_{i}" for i in range(n_keypoints)]
    )

    for i in range(n_keypoints):
        name = f"leave_out_{names[i]}"
        sigmas = baseline_sigmas.copy()
        sigmas[i] = leave_out_value
        configs[name] = sigmas

    return configs


def run_sigma_sensitivity(
    h5_path: str | Path,
    cameras: list[str],
    *,
    sigma_configs: dict[str, np.ndarray] | None = None,
    oksort_kwargs: dict | None = None,
    output_dir: str | Path = "benchmarks/results",
) -> SensitivityResults:
    """Run OKSort with multiple sigma configurations and collect HOTA scores.

    Args:
        h5_path: Path to the AquaPose HDF5 file.
        cameras: List of camera names to evaluate.
        sigma_configs: Dict of config_name -> sigma_array. Defaults to
            build_sigma_configs().
        oksort_kwargs: Additional kwargs for KeypointTracker.
        output_dir: Output directory for TrackEval files.

    Returns:
        SensitivityResults with HOTA scores per configuration.
    """
    from .evaluate import evaluate_trackers
    from .runners import run_oksort

    if sigma_configs is None:
        sigma_configs = build_sigma_configs()

    oksort_kw = oksort_kwargs or {}
    output_dir = Path(output_dir)

    results = SensitivityResults()

    for config_name, sigmas in sigma_configs.items():
        logger.info("Running sigma config: %s", config_name)
        results.configs[config_name] = sigmas.copy()

        # Run OKSort with these sigmas on all cameras
        tracker_results: dict[str, dict[str, object]] = {"OKSort": {}}
        for camera in cameras:
            tracker_result = run_oksort(
                h5_path, camera, sigmas=sigmas, **oksort_kw
            )
            tracker_results["OKSort"][camera] = tracker_result

        # Evaluate
        config_output = output_dir / "sensitivity" / config_name
        benchmark_results = evaluate_trackers(
            h5_path, cameras, tracker_results, config_output
        )

        # Extract HOTA
        oksort_metrics = None
        for tm in benchmark_results.trackers:
            if tm.tracker_name == "OKSort":
                oksort_metrics = tm
                break

        if oksort_metrics:
            results.hota_scores[config_name] = oksort_metrics.aggregated.get(
                "HOTA", 0.0
            )
            results.per_camera[config_name] = {
                cm.camera: cm.metrics.get("HOTA", 0.0)
                for cm in oksort_metrics.per_camera
            }
        else:
            results.hota_scores[config_name] = 0.0

    return results


def plot_sensitivity(
    results: SensitivityResults,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Plot sigma sensitivity bar chart with companion CSV.

    Args:
        results: SensitivityResults from run_sigma_sensitivity.
        output_dir: Directory for output files.

    Returns:
        Tuple of (figure_path, csv_path).
    """
    from .figures import _apply_style, save_figure_with_csv

    import matplotlib.pyplot as plt

    _apply_style()

    config_names = list(results.hota_scores.keys())
    hota_values = [results.hota_scores[name] for name in config_names]

    # Color coding: uniform=blue, tuned=green, leave-outs=orange
    colors = []
    for name in config_names:
        if name == "uniform":
            colors.append("#4878CF")
        elif name == "tuned":
            colors.append("#6ACC65")
        else:
            colors.append("#D65F5F")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(config_names)), hota_values, color=colors)
    ax.set_xlabel("Sigma Configuration")
    ax.set_ylabel("HOTA Score")
    ax.set_title("Sigma Sensitivity Analysis \u2014 HOTA by Configuration")
    ax.set_xticks(range(len(config_names)))
    ax.set_xticklabels(config_names, rotation=45, ha="right")
    ax.set_ylim(0, max(hota_values) * 1.15 if hota_values else 1.0)

    fig.tight_layout()

    output_path = Path(output_dir) / "sigma_sensitivity.png"

    # CSV with sigma values
    n_kpts = max(len(s) for s in results.configs.values()) if results.configs else 0
    csv_data: dict[str, list] = {
        "config_name": config_names,
        "hota": [f"{v:.4f}" for v in hota_values],
    }
    for k in range(n_kpts):
        csv_data[f"sigma_{k}"] = [
            f"{results.configs[name][k]:.4f}" for name in config_names
        ]

    return save_figure_with_csv(fig, csv_data, output_path)
