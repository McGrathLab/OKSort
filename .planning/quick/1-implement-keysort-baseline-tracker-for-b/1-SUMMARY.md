---
phase: quick
plan: 1
subsystem: baselines
tags: [keysort, kalman, tracker, benchmark, baseline]
dependency_graph:
  requires: [src/oksort/types.py, benchmarks/runners.py]
  provides: [baselines/keysort/kalman.py, baselines/keysort/tracker.py, benchmarks/runners.run_keysort]
  affects: [benchmarks/runners.run_all_trackers]
tech_stack:
  added: []
  patterns: [hierarchical-kalman, adaptive-noise-scaling, hungarian-assignment, tdd]
key_files:
  created:
    - baselines/__init__.py
    - baselines/keysort/__init__.py
    - baselines/keysort/kalman.py
    - baselines/keysort/tracker.py
    - tests/unit/test_keysort.py
  modified:
    - benchmarks/runners.py
decisions:
  - "Initiate offsets by computing parent differences in absolute space (not H-inversion), matching the mathematical intent of the hierarchical state"
  - "gamma mitigation clips alpha to [1e-8, 1.0] to prevent division by zero"
  - "Dead tracks removed when age >= max_age (not age > max_age) to match 3-miss death requirement"
metrics:
  duration: "~20 minutes"
  completed: "2026-03-24"
  tasks_completed: 2
  files_created: 5
  files_modified: 1
---

# Quick Task 1: KeySORT Baseline Tracker Summary

**One-liner:** KeySORT hierarchical Kalman filter (4K-state, adaptive alpha/gamma noise, Euclidean Hungarian association) implemented as OKSort-compatible baseline with benchmark runner integration.

## Tasks Completed

| Task | Name | Commit | Key Files |
|------|------|--------|-----------|
| 1 | Implement KeySORT hierarchical Kalman filter and tracker | 7e19281 | baselines/keysort/kalman.py, baselines/keysort/tracker.py, tests/unit/test_keysort.py |
| 2 | Integrate KeySORT into benchmark runners | 559af95 | benchmarks/runners.py |

## What Was Built

### HierarchicalKalmanFilter (`baselines/keysort/kalman.py`)

- State: 4K-dimensional, each keypoint block [x, y, vx, vy]. Central keypoint in absolute coords; all others store offsets from parent.
- H matrix: built by walking ancestor chain for each keypoint; absolute position = sum of offset blocks along root-to-keypoint path.
- Adaptive noise scaling: alpha = tr(S)/tr(S_hat) when observed innovation exceeds theoretical; gamma mitigation over window of past innovations.
- Missing keypoint handling: observed_mask selects rows from H and R — only observed keypoints contribute to update.
- Initialization: positions inverted from absolute to hierarchical (offset = absolute - parent_absolute); velocities start at zero; P0 = Q * 1e10.

### KeySortTracker (`baselines/keysort/tracker.py`)

- Association: average Euclidean distance over shared visible keypoints (detection conf > 0.1), gated at 25px.
- Hungarian assignment via scipy.optimize.linear_sum_assignment.
- Lifecycle: TENTATIVE birth (central kp conf > 0.1), CONFIRMED after n_init=3 consecutive hits, LOST when CONFIRMED with age > 0, removed at age >= max_age=3.
- Keypoint imputation infrastructure: kp_freq running average and kp_last_seen counters tracked (imputation logic ready for use).
- Output: OKSort-compatible Track objects with all required fields.

### Benchmark Integration (`benchmarks/runners.py`)

- run_keysort() follows run_oksort() pattern exactly: same OBB-area scale calculation, same OBB-to-bbox matching for fair IoU evaluation, same TrackerResult output.
- Default AquaPose skeleton: edges=[(0,1),(1,2),(2,3),(3,4),(4,5)], central_idx=0.
- run_all_trackers() gains keysort_kwargs parameter; KeySORT runs immediately after OKSort.

## Test Coverage

12 unit tests covering:
- Kalman predict: zero-velocity stability, constant-velocity propagation
- Kalman update: full-observation pull-toward-measurement, partial-observation behavior, adaptive alpha with large innovation
- Tracker birth: single detection creates TENTATIVE, low-conf central kp blocked
- Tracker confirmation: 3 consecutive hits -> CONFIRMED
- Tracker death: 3 misses -> removed
- Tracker association: two tracks, two detections, correct assignment by distance
- Output types: Track instances with correct field shapes and types

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Ruff lint failures in kalman.py and tracker.py**
- **Found during:** Task 1 commit (pre-commit hook)
- **Issue:** SIM108 (if-else blocks that should be ternary), E741 (ambiguous variable name `I`), F841 (unused variable `obs_mask`)
- **Fix:** Converted if-else blocks to ternary expressions, renamed `I` to `eye`, removed unused `obs_mask` assignment
- **Files modified:** baselines/keysort/kalman.py, baselines/keysort/tracker.py
- **Resolved in:** Task 1 commit (7e19281)

**2. [Rule 1 - Bug] Ruff import sort in runners.py**
- **Found during:** Task 2 commit (pre-commit hook)
- **Issue:** I001 un-sorted import block (boxmot imports)
- **Fix:** `ruff check --fix` auto-sorted the import
- **Files modified:** benchmarks/runners.py
- **Resolved in:** Task 2 commit (559af95)

## Self-Check: PASSED

All created files verified on disk. Both task commits verified in git history.
