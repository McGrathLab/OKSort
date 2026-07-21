---
phase: 02-tracker-engine
plan: 01
subsystem: core-types
tags: [enum, dataclass, track-state, detection, backward-compat]
provides:
  - TrackState enum (TENTATIVE, CONFIRMED, LOST, MERGER)
  - Track output dataclass with 10 fields
  - Detection.det_confidence field (backward compatible)
affects: [tracker-engine, public-api]
tech-stack:
  added: []
  patterns: [frozen-dataclass, post-init-validation, optional-field-default]
key-files:
  created: []
  modified:
    - src/oksort/types.py
    - src/oksort/__init__.py
    - tests/unit/test_types.py
key-decisions:
  - "det_confidence added as the last Detection field with a None default, preserving backward-compatible construction"
  - "Track mirrors Detection's validation style (frozen, eq=False, __post_init__ shape checks)"
  - "TrackState has exactly four members including MERGER for merged-track handling"
duration: unknown
completed: 2026-03-24
---

# Phase 2 Plan 01: Tracker Output Types Summary

**Added the TrackState enum, the Track output dataclass, and a backward-compatible det_confidence field to Detection, defining the types the tracker engine produces and consumes.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 2
- **Files modified:** 3 (254 insertions)

## Accomplishments
- Added `TrackState(Enum)` with exactly four members: TENTATIVE, CONFIRMED, LOST, MERGER (TRK-07, TRK-08).
- Added the frozen `Track` dataclass with all ten fields: `track_id`, `keypoints` (K,2), `keypoint_conf` (K,), `state`, `det_confidence`, `scale`, `velocities` (K,2), `age`, `hit_streak`, `detected_count`.
- `Track.__post_init__` validates keypoints/velocities shapes, keypoint_conf length, and non-negative/positive numeric constraints, mirroring Detection's style.
- Added `det_confidence: float | None = None` to Detection as a trailing optional field (TRK-02), keeping existing construction working — all prior Detection tests pass unchanged.
- Exported `Track` and `TrackState` from the `oksort` package (kept `__all__` alphabetical).

## Task Commits
1. **TrackState enum, Track dataclass, Detection.det_confidence** - `6db9191`

## Files Created/Modified
- `src/oksort/types.py` - TrackState enum, Track dataclass, det_confidence field on Detection
- `src/oksort/__init__.py` - added Track and TrackState to imports and __all__
- `tests/unit/test_types.py` - tests for TrackState members, Track creation/validation/frozen, and Detection det_confidence backward-compat

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. `det_confidence` was placed last with a `None` default so existing positional Detection construction remains valid; the tracker later falls back to the mean of `keypoint_conf` when it is None. No validation is applied to `det_confidence` itself since the tracker owns the thresholding. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
The output type (Track), state enum (TrackState), and the confidence field needed for high/low-confidence splitting are in place and exported. This unblocks the `_Track` state machine (Plan 02-02) and the `KeypointTracker` public API (Plan 02-03).
