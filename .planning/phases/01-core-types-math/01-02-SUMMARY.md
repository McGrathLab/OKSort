---
phase: 01-core-types-math
plan: 02
subsystem: state-estimation
tags: [kalman-filter, constant-velocity, numpy, keypoints, serialization]
provides:
  - KeypointKalmanFilter with predict/update for arbitrary-K state
  - Confidence-scaled measurement noise
  - get_state/from_state serialization round-trip
affects: [tracker-engine, ORU-recovery]
tech-stack:
  added: []
  patterns: [constant-velocity-model, 4K-dimensional-state, confidence-scaled-noise]
key-files:
  created:
    - src/oksort/kalman.py
    - tests/unit/test_kalman.py
  modified:
    - src/oksort/__init__.py
key-decisions:
  - "State vector layout is per-keypoint 4-element blocks [x, y, vx, vy], giving a 4K-dimensional state"
  - "Measurement noise R scales as base_r / conf_i, with confidence clamped to a 1e-4 minimum to prevent infinite R"
  - "Covariance is symmetrized after predict and update to preserve numerical stability"
duration: unknown
completed: 2026-03-24
---

# Phase 1 Plan 02: Keypoint Kalman Filter Summary

**Implemented a constant-velocity Kalman filter that tracks arbitrary-K keypoints in a 4K-dimensional state, scales measurement noise by per-keypoint confidence, and serializes/restores state losslessly.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 1 (TDD feature)
- **Files modified:** 3 (514 insertions)

## Accomplishments
- Implemented `KeypointKalmanFilter(n_keypoints, base_r, process_noise_position, process_noise_velocity)` building the transition matrix F, measurement matrix H, and process noise Q for a constant-velocity model (KF-01).
- `predict()` advances mean via `F @ mean`, covariance via `F @ P @ F.T + Q`, and symmetrizes covariance.
- `update(keypoints, keypoint_conf)` incorporates measurements with R diagonal `base_r / max(conf_i, 1e-4)`, so low confidence yields high uncertainty and high confidence yields base noise (KF-02).
- Verified the predict/update round-trip is lossless under identity noise for K=4, 6, 17.
- `initiate()` seeds state from the first observation (positions measured, velocities zero).
- `get_state()`/`from_state()` provide lossless state serialization for ORU recovery downstream (KF-03).
- `predicted_keypoints` and `predicted_velocities` properties reshape state to (K,2).
- Exported `KeypointKalmanFilter` from the `oksort` package.

## Task Commits
1. **KeypointKalmanFilter predict/update/state serialization** - `9a95861`

## Files Created/Modified
- `src/oksort/kalman.py` - KeypointKalmanFilter class (predict, update, initiate, get_state, from_state, predicted_keypoints/velocities)
- `tests/unit/test_kalman.py` - TDD unit tests for construction, predict/update cycle, R scaling, and state serialization
- `src/oksort/__init__.py` - export of KeypointKalmanFilter

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. The state vector uses per-keypoint 4-element blocks `[x, y, vx, vy]` so the filter generalizes to any K. Confidence is clamped to `1e-4` before forming R to avoid division blow-up on near-zero-confidence keypoints. Covariance is symmetrized after both predict and update for numerical stability. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
The Kalman filter is fully tested and exported. Its `get_state`/`from_state` API is the mechanism the Plan 02-02 `_Track` state machine uses for ORU (observation-centric re-update), and its `predicted_keypoints` feed the cost functions from Plan 01-03.
