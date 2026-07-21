---
phase: 02-tracker-engine
plan: 03
subsystem: tracker-engine
tags: [keypoint-tracker, two-phase-matching, hungarian, merger-detection, public-api]
provides:
  - KeypointTracker public class
  - Two-phase (high/low confidence) matching
  - Merger detection with extended max_age
  - Track birth/death and out-of-frame culling
  - Per-frame Track snapshots
affects: [benchmark-harness, public-api]
tech-stack:
  added: []
  patterns: [two-phase-matching, hungarian-assignment, per-frame-snapshot, configurable-defaults]
key-files:
  created: []
  modified:
    - src/oksort/tracker.py
    - src/oksort/__init__.py
    - tests/unit/test_tracker.py
key-decisions:
  - "Phase 1 matches high-confidence detections against all tracks; Phase 2 matches low-confidence detections only against tracks that were active (tsu==0) before matching"
  - "Effective max_age is extended to merger_max_age when a track is in merger state"
  - "det_confidence falls back to mean(keypoint_conf) when Detection.det_confidence is None"
  - "Out-of-frame culling is opt-in, enabled only when frame_size is provided"
  - "Package remains installable with only numpy+scipy (PKG-01/PKG-02)"
duration: unknown
completed: 2026-03-24
---

# Phase 2 Plan 03: KeypointTracker Public API Summary

**Implemented KeypointTracker, the main public class orchestrating two-phase Hungarian matching, merger detection, track birth/death, out-of-frame culling, and per-frame Track snapshots for arbitrary-K skeletons.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 1 (TDD feature)
- **Files modified:** 3 (710 insertions)

## Accomplishments
- Implemented `KeypointTracker(n_keypoints, ...)` with all source-matching configurable defaults (max_age=15, n_init=3, det_thresh=0.5, lambda_ocm=0.2, match_cost_threshold=1.2, ocr_threshold=0.5, max_match_distance=75.0, merger_distance=30.0, merger_max_age=90, etc.), validating sigmas at init (TRK-01).
- `update(detections) -> list[Track]` runs the full per-frame loop: confidence computation/filtering, high/low-confidence split, predict-all, snapshot tsu, two-phase Hungarian matching, birth, death, optional out-of-frame culling, and snapshot building.
- **Two-phase matching**: Phase 1 matches high-confidence detections against all tracks; Phase 2 matches remaining low-confidence detections against unmatched tracks that were active (tsu==0) before matching (TRK-06).
- **Merger detection**: unmatched tracks whose reference keypoint lies within `merger_distance` of a matched track's reference keypoint enter merger state with extended `merger_max_age` (TRK-07).
- **Track birth**: unmatched high-confidence detections at or above `birth_thresh` create new tentative tracks. **Death**: tracks exceeding effective max_age are deleted.
- **Out-of-frame culling** removes coasting tracks whose reference keypoint exits `frame_size` bounds; disabled when `frame_size` is None.
- `update()` returns Track snapshots for all active tracks, with per-track state resolved to TENTATIVE/CONFIRMED/LOST/MERGER.
- Verified for arbitrary K (4, 6, 17). `KeypointTracker` exported; core install remains numpy+scipy only (PKG-01, PKG-02).

## Task Commits
1. **KeypointTracker with two-phase matching, merger detection, public API** - `56b5c73`

## Files Created/Modified
- `src/oksort/tracker.py` - KeypointTracker class added below _Track (construction, _get_det_confidence, _run_matching, update loop, snapshot creation)
- `src/oksort/__init__.py` - added KeypointTracker to imports and __all__
- `tests/unit/test_tracker.py` - integration tests (birth, confirmation, persistent IDs, two-phase matching, death, merger, ORU/OCR recovery, out-of-frame culling, arbitrary K)

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. `time_since_update` is snapshotted before matching so Phase 2's "recently active" set is not corrupted by Phase 1 updates. Detection confidence falls back to `mean(keypoint_conf)` when `det_confidence` is None. Last-matched detection info (conf, det_confidence, scale) is cached per track in `_last_det_info` to populate Track snapshots even while a track coasts. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
Phase 2 delivers the complete, installable tracker: `KeypointTracker.update(detections)` returns a list of `Track` snapshots for any K. This is the exact interface the Phase 3 benchmark harness drives via its OKSort runner to compare against boxmot competitors.
