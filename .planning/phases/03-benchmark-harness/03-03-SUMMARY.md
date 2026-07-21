---
phase: 03-benchmark-harness
plan: 03
subsystem: benchmark-reporting
tags: [matplotlib, figures, csv-export, sigma-sensitivity, hota, visualization]
provides:
  - Figure generation (metrics bar, timing bar, frame comparison)
  - save_figure_with_csv companion CSV export
  - Sigma sensitivity analysis (build_sigma_configs, run_sigma_sensitivity, plot_sensitivity)
  - Full benchmarks public API
affects: [dissertation-figures]
tech-stack:
  added: []
  patterns: [figure-plus-csv-pairing, academic-matplotlib-style, leave-one-out-sensitivity]
key-files:
  created:
    - benchmarks/figures.py
    - benchmarks/sensitivity.py
    - tests/unit/test_figures.py
    - tests/unit/test_sensitivity.py
  modified:
    - benchmarks/__init__.py
key-decisions:
  - "Every figure is paired with a companion CSV via save_figure_with_csv so plots can be reproduced from data alone (BENCH-04)"
  - "Figures use an academic matplotlib style: white background, y-only gridlines, no top/right spines, 300 DPI"
  - "Sigma configs include uniform, tuned (AQUAPOSE_SIGMAS), and per-keypoint leave-out variants"
  - "matplotlib Agg backend is used for headless testing"
duration: unknown
completed: 2026-03-24
---

# Phase 3 Plan 03: Figures & Sigma Sensitivity Summary

**Completed the benchmark harness with academic-style matplotlib figures, companion CSV export for every plot, and a sigma sensitivity analysis demonstrating per-keypoint influence on HOTA.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 2
- **Files modified:** 5 (844 insertions)

## Accomplishments
- Implemented `save_figure_with_csv` writing a 300 DPI PNG plus a companion CSV derived from the plotted data, so every figure is independently reproducible (BENCH-04).
- Implemented `plot_metrics_bar` (grouped HOTA/MOTA/IDF1 by tracker), `plot_timing_bar` (wall-clock per tracker), `plot_frame_comparison` (side-by-side tracker overlays with GT for a frame range, BENCH-03), and a `plot_all` convenience wrapper.
- Added `_apply_style` academic matplotlib style: white background, y-only light gridlines, no top/right spines, tight layout.
- Implemented sigma sensitivity: `AQUAPOSE_SIGMAS`/`AQUAPOSE_KEYPOINT_NAMES` constants, `build_sigma_configs` (uniform, tuned, and per-keypoint leave-out configs), `run_sigma_sensitivity` (runs OKSort per config and collects HOTA), and `plot_sensitivity` (bar chart + CSV with per-config sigma values).
- Added `SensitivityResults` dataclass.
- Expanded `benchmarks/__init__.py` to export the full public API across loader, adapters, runners, evaluate, figures, and sensitivity.
- Tests use the Agg backend and `tmp_path`, verifying PNG+CSV creation, CSV content, and config construction.

## Task Commits
1. **figure generation, CSV export, sigma sensitivity analysis** - `1765fcc`

## Files Created/Modified
- `benchmarks/figures.py` - _apply_style, save_figure_with_csv, plot_metrics_bar, plot_timing_bar, plot_frame_comparison, plot_all
- `benchmarks/sensitivity.py` - AQUAPOSE constants, build_sigma_configs, run_sigma_sensitivity, plot_sensitivity, SensitivityResults
- `tests/unit/test_figures.py` - figure generation and CSV export tests
- `tests/unit/test_sensitivity.py` - sigma config and sensitivity plot tests
- `benchmarks/__init__.py` - full public API exports across all benchmark modules

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. Each figure is deliberately paired with a CSV so dissertation plots can be regenerated from data without rerunning trackers. The sensitivity analysis uses a leave-one-out design (one keypoint's sigma raised to a large value while others stay tuned) to isolate each keypoint's contribution to HOTA. Headless testing uses `matplotlib.use("Agg")`. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
This plan completes the benchmark harness (Phase 3) and the milestone: OKSort has core types/math (Phase 1), a full tracker engine (Phase 2), and an end-to-end benchmark harness producing metrics, timing, frame comparisons, and sigma sensitivity reports with reproducible CSV companions.
