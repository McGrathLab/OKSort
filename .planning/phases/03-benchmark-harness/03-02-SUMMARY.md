---
phase: 03-benchmark-harness
plan: 02
subsystem: benchmark-execution
tags: [runners, boxmot, bytetrack, ocsort, strongsort, trackeval, hota, mota, idf1]
provides:
  - run_oksort, run_boxmot_tracker, run_all_trackers
  - TrackerResult dataclass with wall-clock timing
  - evaluate_trackers TrackEval wrapper (HOTA/MOTA/IDF1)
affects: [figures, sigma-sensitivity]
tech-stack:
  added: []
  patterns: [tracker-adapter, lazy-boxmot-import, programmatic-trackeval, wall-clock-timing]
key-files:
  created:
    - benchmarks/runners.py
    - benchmarks/evaluate.py
    - tests/unit/test_runners.py
    - tests/unit/test_evaluate.py
  modified: []
key-decisions:
  - "OKSort scale is computed from OBB corners via the shoelace-area formula, then sqrt"
  - "boxmot trackers receive a dummy blank image for StrongSORT compatibility; failing trackers are logged and skipped"
  - "boxmot is imported lazily inside run_all_trackers so unit tests need no boxmot install"
  - "TrackEval is configured programmatically; MOTA comes from CLEAR and IDF1 from Identity metrics"
duration: unknown
completed: 2026-03-24
---

# Phase 3 Plan 02: Tracker Runners & Evaluation Summary

**Built the tracker execution runners for OKSort and three boxmot competitors with wall-clock timing, plus the TrackEval wrapper computing HOTA/MOTA/IDF1 per tracker per camera.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 2
- **Files modified:** 4 (860 insertions)

## Accomplishments
- `run_oksort(h5_path, camera, ...)` converts each HDF5 detection dict into a `Detection` (scale = sqrt of shoelace OBB area, det_confidence from data), feeds `KeypointTracker.update()` per frame, extracts per-track bboxes from keypoints, and times the loop with `perf_counter` (BENCH-01, BENCH-06).
- `run_boxmot_tracker(...)` converts OBB to xyxy, stacks detections as (N,6) `[x1,y1,x2,y2,conf,0]`, feeds `tracker.update(dets, img)` with a dummy blank image, and captures timing.
- `run_all_trackers(...)` orchestrates OKSort + ByteTrack + OC-SORT + StrongSORT with lazy boxmot import and per-tracker error handling (failing trackers are logged and skipped).
- Added `TrackerResult` dataclass (per_frame_results, elapsed_seconds, tracker_name) and helpers `_obb_area` (shoelace) and `_track_to_bbox`.
- `evaluate_trackers(...)` prepares the MOTChallenge directory (GT + seqinfo), writes tracker outputs, and runs TrackEval programmatically for HOTA/CLEAR/Identity, returning `BenchmarkResults` with per-camera and aggregated (mean) metrics (BENCH-02).
- Added `CameraMetrics`, `TrackerMetrics`, and `BenchmarkResults` dataclasses.
- Tests mock boxmot tracker classes and TrackEval so the non-slow suite needs neither installed.

## Task Commits
1. **tracker runners OKSort + boxmot, TrackEval evaluation** - `f41c954`

## Files Created/Modified
- `benchmarks/runners.py` - TrackerResult, _obb_area, _track_to_bbox, run_oksort, run_boxmot_tracker, run_all_trackers
- `benchmarks/evaluate.py` - metrics dataclasses, prepare_mot_directory, write_tracker_results, run_trackeval, evaluate_trackers
- `tests/unit/test_runners.py` - runner adapter tests with mock HDF5 and mock boxmot trackers
- `tests/unit/test_evaluate.py` - MOTChallenge generation and mocked-TrackEval tests

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. OKSort's scale input is derived from the OBB area (shoelace formula then square root) to approximate object size for OKS. boxmot trackers are handed a synthetic blank image because StrongSORT expects an image argument even when only bbox metrics matter, and any tracker that raises (e.g. StrongSORT without real imagery) is caught and skipped rather than aborting the run. boxmot is imported lazily so the unit suite runs without the optional dependency. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
With runners producing per-frame results plus timing, and TrackEval yielding HOTA/MOTA/IDF1 in `BenchmarkResults`, Plan 03-03 can consume these outputs directly for figure generation, CSV export, and sigma sensitivity analysis.
