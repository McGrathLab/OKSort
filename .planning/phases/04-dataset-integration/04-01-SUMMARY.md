---
phase: 04-dataset-integration
plan: 01
subsystem: benchmark-data
tags: [posetrack21, mot-challenge, keypoint-loader, tdd, oks]

# Dependency graph
requires: []
provides:
  - "benchmarks/posetrack_loader.py: load_sequences() + iter_frames() for PoseTrack21 val split"
  - "PoseTrack21 detection-dict contract (keypoints, keypoint_conf, bbox, det_confidence, gt_track_id)"
  - "POSETRACK_KEYPOINT_NAMES constant documenting the non-COCO 17-point order"
affects: [04-02-runner-generalization, 04-03-3dpop-loader, phase-07-evaluation]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Mirror benchmarks/loader.py's SequenceInfo/load_sequences/iter_frames triad for new dataset loaders"
    - "Join MOT-format sibling files (gt.txt, gt_kpts.txt) by (frame, id) key, never by row position"
    - "Axis-aligned bbox key replaces AquaPose's obb_points/obb_angle pair for datasets that ship native boxes"

key-files:
  created:
    - benchmarks/posetrack_loader.py
    - tests/unit/test_posetrack_loader.py
  modified: []

key-decisions:
  - "Used stdlib csv (not numpy.loadtxt/pandas) to parse gt.txt/gt_kpts.txt, keeping the core+benchmark loader stdlib+numpy only"
  - "Detection dict key gt_track_id sources exclusively from MOT gt.txt id column, never COCO JSON track_id (separate, non-overlapping ID spaces per RESEARCH.md Pitfall 2)"
  - "frame_map is an identity map {frame: frame} since PoseTrack21 gt.txt frame numbers are already 1-indexed contiguous per sequence"

patterns-established:
  - "New per-dataset loader modules are standalone (not a shared base class) but expose the same load_sequences/iter_frames/SequenceInfo shape as benchmarks/loader.py"

requirements-completed: [DATA-04]

# Metrics
duration: 25min
completed: 2026-07-21
---

# Phase 4 Plan 01: PoseTrack21 Loader Summary

**PoseTrack21 val-split loader (`benchmarks/posetrack_loader.py`) parsing MOT-format `gt.txt`/`gt_kpts.txt` joined by (frame, id) key, yielding labeled-frames-only detection dicts with K=17 keypoints, binary keypoint confidence, and axis-aligned bboxes.**

## Performance

- **Duration:** 25 min
- **Started:** 2026-07-21T15:47:00Z
- **Completed:** 2026-07-21T16:12:45Z
- **Tasks:** 2
- **Files modified:** 2 (both new)

## Accomplishments
- `load_sequences()` enumerates all 170 real PoseTrack21 val sequences from `data/PoseTrack21/posetrack_mot/mot/val/`, computing labeled-frame counts, MOT GT id sets, and an identity frame_map
- `iter_frames()` yields only labeled frames (skipping the dense, interpolated gt.txt bbox track), with each detection carrying the new `bbox`-based contract (`keypoints`, `keypoint_conf`, `bbox`, `det_confidence`, `gt_track_id`) that Plan 02's runner generalization and Plan 03's 3D-POP loader will both target
- `POSETRACK_KEYPOINT_NAMES` constant locks in PoseTrack21's actual (non-COCO) 17-keypoint order, preventing silent COCO-sigma misapplication downstream
- 11 tests, all validated against the real on-disk `000342_mpii_test` sequence (no mocks) — proves labeled-frame filtering, binary confidence mapping, safe (0,0) coordinates for unlabeled keypoints, and the exact detection-dict key set

## Task Commits

Each task was committed atomically:

1. **Task 1: Write failing loader tests against the real val sequence (TDD RED)** - `f63ac01` (test)
2. **Task 2: Implement posetrack_loader.py to pass the tests (TDD GREEN)** - `03b09d0` (feat)

**Plan metadata:** (pending — this commit)

_Note: No separate refactor commit was needed; `ruff format` reformatting was applied before the GREEN commit._

## Files Created/Modified
- `benchmarks/posetrack_loader.py` - PoseTrack21 val-split loader: `SequenceInfo`, `load_sequences()`, `iter_frames()`, `POSETRACK_KEYPOINT_NAMES`, `N_KEYPOINTS`
- `tests/unit/test_posetrack_loader.py` - 11 tests against real `data/PoseTrack21/` val data, module-skipped when data absent

## Decisions Made
- Parsed `gt.txt`/`gt_kpts.txt` with stdlib `csv.reader` (no pandas/numpy.loadtxt dependency) since both files are simple flat CSVs with no header — keeps this loader dependency-free within the existing `benchmark` extras (h5py, boxmot, matplotlib, trackeval)
- Joined the two MOT files strictly by `(frame, id)` dict key (not row position), per RESEARCH.md Pitfall 4, even though empirically the row order matches
- `gt_track_id` sources only from `gt.txt`'s `id` column; the COCO JSON's `track_id` is a documented decoy (different ID space, verified `{0,1}` vs `{13,14}` for the same sequence) and is never read by this loader

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required. `ruff`/`pytest`/`numpy`/`scipy` already present in the active environment; no new dependencies added.

## Next Phase Readiness

- `benchmarks/posetrack_loader.py` is ready for Plan 02 (runner generalization) to consume via its `bbox`-native detection-dict contract (`scale = sqrt(bbox area)` per locked CONTEXT.md decision)
- Detection-dict key contract (`keypoints`, `keypoint_conf`, `bbox`, `det_confidence`, `gt_track_id`) is now the template Plan 03's 3D-POP loader should also target
- No blockers. `data/PoseTrack21/` images are not yet downloaded (deferred to Phase 5 per STATE.md) but are not needed for this GT-only loader

---
*Phase: 04-dataset-integration*
*Completed: 2026-07-21*

## Self-Check: PASSED

- FOUND: benchmarks/posetrack_loader.py
- FOUND: tests/unit/test_posetrack_loader.py
- FOUND: f63ac01 (test commit)
- FOUND: 03b09d0 (feat commit)
