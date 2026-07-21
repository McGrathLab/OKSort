---
phase: 02-tracker-engine
plan: 02
subsystem: tracker-engine
tags: [state-machine, oru, ocr, occlusion-recovery, kalman, deque]
provides:
  - _Track internal per-track state machine
  - ORU (observation-centric re-update) occlusion recovery
  - OCR (observation-centric recovery from history)
  - TENTATIVE to CONFIRMED lifecycle
affects: [keypoint-tracker, two-phase-matching]
tech-stack:
  added: []
  patterns: [per-track-state-machine, pre-coast-state-save, bounded-obs-history-deque]
key-files:
  created:
    - src/oksort/tracker.py
    - tests/unit/test_tracker.py
  modified: []
key-decisions:
  - "Pre-coast KF state is saved only on the first mark_missed and cleared on re-match, so ORU restores the true pre-occlusion state"
  - "OCR scans a deque(maxlen=5) of observations in reverse and applies a KF update on the first OKS above threshold"
  - "OCR scale is derived from keypoint spread: sqrt(sum(std(obs)**2)*K + 1.0)"
  - "TENTATIVE transitions to CONFIRMED once hit_streak reaches n_init (default 3)"
duration: unknown
completed: 2026-03-24
---

# Phase 2 Plan 02: _Track State Machine (ORU/OCR) Summary

**Implemented the internal _Track state machine that wraps the Kalman filter with tentative/confirmed lifecycle, ORU pre-coast state restoration, and OCR observation-history recovery.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 1 (TDD feature)
- **Files modified:** 2 (457 insertions)

## Accomplishments
- Implemented `_Track` wrapping `KeypointKalmanFilter` with lifecycle state (starts TENTATIVE, `hit_streak`/`detected_count`=1 for the initial detection).
- TENTATIVE to CONFIRMED transition after `n_init` (default 3) consecutive `match_update()` calls (TRK-02).
- `mark_missed()` increments `time_since_update`, resets `hit_streak`, and saves pre-coast KF state on the first miss only (not overwritten on subsequent misses) (TRK-03).
- **ORU**: when a coasting track is re-matched, `match_update()` restores the KF from pre-coast state via `from_state()`, applies the update, and clears the saved state — avoiding accumulated coast drift (TRK-04).
- **OCR**: `attempt_ocr(sigmas, ocr_threshold)` scans a `deque(maxlen=5)` of observations in reverse, computing OKS between predicted keypoints and each stored observation (scale from keypoint spread), applying a KF update and returning True on the first match above threshold (TRK-05).
- Merger state fields (`merger_partner_id`, `merger_frames`) are tracked and cleared on `match_update()`.
- Track IDs are unique, monotonically incrementing integers.

## Task Commits
1. **_Track state machine with ORU/OCR recovery** - `5962dff`

## Files Created/Modified
- `src/oksort/tracker.py` - _Track class (lifecycle, mark_missed, match_update, attempt_ocr, predicted_keypoints/velocities, merger state)
- `tests/unit/test_tracker.py` - TDD tests for lifecycle, ORU restoration, OCR history recovery, and pre-coast save semantics

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. Pre-coast state is captured only on the first `mark_missed()` so that after several coasted frames ORU snaps back to the genuine pre-occlusion estimate rather than a drifted one. OCR derives a synthetic scale from the observation's keypoint spread (`sqrt(sum(std(obs, axis=0)**2)*K + 1.0)`) because no detection scale is available during history recovery. The observation history is bounded to 5 frames via a `deque(maxlen=5)`. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
`_Track` provides the per-track lifecycle, recovery, and merger primitives that the `KeypointTracker` public class (Plan 02-03) orchestrates in its per-frame predict/match/birth/death loop. It imports `KeypointKalmanFilter` (01-02) and `oks_cost_matrix` (01-03), confirming the Phase 1 foundation integrates as intended.
