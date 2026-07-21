---
phase: 03-benchmark-harness
plan: 01
subsystem: benchmark-data
tags: [hdf5, h5py, obb, motchallenge, trackeval, data-loading]
provides:
  - HDF5 loader (load_sequences, iter_frames)
  - OBB-to-bbox conversion (single + batched)
  - MOTChallenge format adapters (gt, tracker, seqinfo)
  - benchmark optional dependency extras
affects: [benchmark-runners, evaluation, figures]
tech-stack:
  added: [h5py>=3.0, boxmot>=16.0, matplotlib>=3.7, trackeval]
  patterns: [generator-frame-iteration, sparse-frame-remapping, optional-extras]
key-files:
  created:
    - benchmarks/__init__.py
    - benchmarks/loader.py
    - benchmarks/adapters.py
    - tests/unit/test_loader.py
    - tests/unit/test_adapters.py
  modified:
    - pyproject.toml
    - .gitignore
key-decisions:
  - "Benchmark dependencies (boxmot, h5py, matplotlib, trackeval) live in optional [benchmark] extras, keeping core install numpy+scipy only (BENCH-05)"
  - "Sparse HDF5 frame numbers are remapped to contiguous 1-indexed IDs via frame_map for MOTChallenge/TrackEval"
  - "gt_fish_id == -1 rows are preserved during iteration but excluded when writing MOTChallenge GT"
  - "GT track IDs are remapped to positive integers starting at 1 as MOTChallenge requires"
duration: unknown
completed: 2026-03-24
---

# Phase 3 Plan 01: Benchmark Data Layer Summary

**Built the HDF5 loading and format-conversion foundation for the benchmark harness: per-camera frame iteration, OBB-to-bbox conversion, and MOTChallenge file generation for TrackEval.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 2
- **Files modified:** 7 (744 insertions)

## Accomplishments
- Added a `[project.optional-dependencies]` `benchmark` extra (`boxmot>=16.0`, `h5py>=3.0`, `matplotlib>=3.7`, `trackeval` from git) and test-env h5py, keeping core dependencies numpy+scipy only (BENCH-05).
- Implemented `load_sequences(h5_path)` returning per-camera `SequenceInfo` (camera, detection/frame counts, frame range, unique GT IDs excluding -1, and a `frame_map` from original to contiguous 1-indexed frames) (DATA-01).
- Implemented `iter_frames(h5_path, camera)` generator grouping rows by frame and yielding `(original_frame_number, detections)` with per-detection dicts: keypoints (6,2), keypoint_conf (6,), obb_points (4,2), obb_angle, det_confidence, gt_fish_id.
- Implemented `obb_to_bbox` and vectorized `obb_to_bbox_batch` converting OBB corners to axis-aligned (x1,y1,x2,y2) boxes (DATA-02).
- Implemented MOTChallenge adapters: `write_mot_gt` (excludes gt_fish_id==-1, remaps frames/IDs), `write_mot_tracker`, and `write_seqinfo` (DATA-03).
- Added `benchmarks/results/` to `.gitignore`.
- Tests use mock HDF5 files built with h5py and `tmp_path`, covering sparse-frame remapping and format correctness.

## Task Commits
1. **HDF5 loader, OBB-to-bbox, MOTChallenge adapters, benchmark extras** - `a07cf5f`

## Files Created/Modified
- `benchmarks/loader.py` - load_sequences, iter_frames, SequenceInfo
- `benchmarks/adapters.py` - obb_to_bbox, obb_to_bbox_batch, write_mot_gt, write_mot_tracker, write_seqinfo
- `benchmarks/__init__.py` - package docstring and public API exports
- `tests/unit/test_loader.py` - HDF5 loading tests with mock data
- `tests/unit/test_adapters.py` - OBB conversion and MOTChallenge format tests
- `pyproject.toml` - benchmark optional extras and test-env deps
- `.gitignore` - ignore benchmarks/results/

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. Benchmark tooling is isolated in an optional extra so the published library stays lightweight. Sparse HDF5 frame numbers are remapped via `frame_map` because TrackEval/MOTChallenge expect contiguous 1-indexed sequences. `gt_fish_id == -1` rows (false positives) are kept during raw iteration so downstream code can decide, but excluded when writing GT. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
The data layer (loading, OBB conversion, MOTChallenge writers) is complete and tested, providing the inputs the Plan 03-02 tracker runners and TrackEval evaluation depend on.
