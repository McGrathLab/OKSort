---
phase: 04-dataset-integration
plan: 02
subsystem: benchmark-harness
tags: [trackeval, mot-challenge, runner-generalization, posetrack21, oks]

# Dependency graph
requires:
  - phase: 04-dataset-integration (plan 01)
    provides: "benchmarks/posetrack_loader.py: K=17 PoseTrack21 loader (load_sequences/iter_frames, bbox-native detection dicts)"
provides:
  - "run_oksort/run_keysort accept loader_module + n_keypoints (arbitrary K), with a bbox-native code path alongside the unchanged AquaPose OBB path"
  - "write_mot_gt_bbox: bbox-aware MOT GT writer for bbox+gt_track_id detection dicts"
  - "prepare_mot_directory_generic: dataset-agnostic MOT-directory prep (sequences dict + frames-iterator callable), with prepare_mot_directory delegating to it for AquaPose"
  - "write_seqinfo seq_length override for sparse/identity frame_maps (PoseTrack21-style)"
  - "run_trackeval NumPy>=1.24 compatibility shim (np.float/np.bool/np.int)"
  - "Real, passing K=17 TrackEval smoke test against data/PoseTrack21 (000342_mpii_test)"
affects: [04-03-3dpop-loader, phase-07-evaluation]

# Tech tracking
tech-stack:
  added: ["trackeval (installed from git, previously absent in this environment)"]
  patterns:
    - "Per-detection box-source branch (bbox key vs obb_points key) rather than a global mode flag, so a single frame's detections determine which geometry path runs"
    - "Generalize by delegation: prepare_mot_directory(h5_path-based) now calls prepare_mot_directory_generic(sequences+iter_frames_fn-based) instead of forking logic"
    - "Third-party API-drift shims (np.float/bool/int) applied narrowly inside the function that needs them, not globally at import time"

key-files:
  created:
    - tests/unit/test_posetrack_evaluate.py
  modified:
    - benchmarks/runners.py
    - benchmarks/adapters.py
    - benchmarks/evaluate.py
    - tests/unit/test_runners.py
    - tests/unit/test_adapters.py

key-decisions:
  - "run_oksort/run_keysort renamed positional params h5_path/camera -> source/seq_name (no keyword callers existed in the repo; all call sites use positional args) to reflect multi-dataset generality"
  - "run_keysort raises ValueError (not a silent fallback) when n_keypoints != 6 and no edges/central_idx supplied, per plan's explicit anti-silent-reuse requirement"
  - "write_mot_gt_bbox added as a new function rather than parameterizing write_mot_gt, to keep the AquaPose OBB writer's tests/behavior completely untouched"
  - "write_seqinfo gained an optional seq_length override (defaults to len(frame_map), preserving AquaPose behavior) because PoseTrack21's identity frame_map over labeled-only frames is sparse -- seqLength must be the max raw frame number, not the labeled-frame count, or TrackEval rejects later frames as 'invalid timesteps'"
  - "Added a narrow NumPy compatibility shim inside run_trackeval (np.float/np.bool/np.int) since the last-released TrackEval (2022) predates their removal in NumPy >=1.24; scoped to the function call rather than module-level to avoid polluting global numpy state elsewhere"

patterns-established:
  - "New per-dataset MOT-eval integration point: prepare_mot_directory_generic(output_dir, sequences, cameras, *, iter_frames_fn, gt_writer, img_width, img_height) is now the extension point future datasets (3D-POP, Phase 7 unification) should call directly rather than reimplementing directory prep"

requirements-completed: [DATA-06]

# Metrics
duration: 55min
completed: 2026-07-21
---

# Phase 4 Plan 02: Runner Generalization + Real K=17 TrackEval Smoke Summary

**De-hardcoded `runners.py`'s AquaPose-only `n_keypoints=6`/OBB coupling into a dual-path (bbox-native + OBB) generic runner, added a bbox-aware MOT GT writer, generalized `evaluate.py`'s directory prep, and proved a real PoseTrack21 K=17 sequence flows end-to-end through TrackEval (HOTA/MOTA/IDF1 all finite).**

## Performance

- **Duration:** 55 min
- **Started:** 2026-07-21T16:15:00Z
- **Completed:** 2026-07-21T17:10:00Z
- **Tasks:** 2
- **Files modified:** 6 (5 modified, 1 created)

## Accomplishments
- `run_oksort`/`run_keysort` accept `loader_module` + `n_keypoints` (arbitrary K), with per-detection branching between a bbox-native path (`scale = sqrt(bbox area)`, tracker output = keypoint-extent) and the fully-preserved AquaPose OBB path (OBB-derived scale/box, closest-detection bbox substitution)
- `run_keysort` raises a clear `ValueError` instead of silently reusing the fish skeleton topology when `n_keypoints != 6` and no `edges`/`central_idx` are supplied
- `write_mot_gt_bbox` writes a valid MOT gt.txt directly from `bbox` + `gt_track_id` detection-dict keys, reusing the existing id-remap pattern
- `evaluate.py`'s `prepare_mot_directory` now delegates to a new `prepare_mot_directory_generic(output_dir, sequences, cameras, *, iter_frames_fn, gt_writer, ...)`, foreshadowing Phase 7's cross-dataset unification
- Real end-to-end proof: `data/PoseTrack21/posetrack_mot/mot/val/000342_mpii_test` (K=17, 48 labeled frames) written to a MOTChallenge directory via `write_mot_gt_bbox`, tracked with `run_oksort`, and ingested by a real installed TrackEval — HOTA/MOTA/IDF1 all returned as finite floats

## Task Commits

Each task was committed atomically:

1. **Task 1: Parameterize runners + add bbox-native path + bbox-aware GT writer** - `0c07db1` (feat)
2. **Task 2: Add per-dataset MOT-directory glue + real TrackEval ingestion smoke test** - `f874c20` (feat)

**Plan metadata:** (pending — this commit)

## Files Created/Modified
- `benchmarks/runners.py` - `run_oksort`/`run_keysort` parameterized (`loader_module`, `n_keypoints`), new `_resolve_detection_box_and_scale` helper for the bbox-vs-OBB branch, `run_keysort` ValueError guard for non-fish skeletons without explicit topology
- `benchmarks/adapters.py` - new `write_mot_gt_bbox`; `write_seqinfo` gained an optional `seq_length` override
- `benchmarks/evaluate.py` - new `prepare_mot_directory_generic`; `prepare_mot_directory` now delegates to it; `run_trackeval` gained a NumPy>=1.24 compatibility shim
- `tests/unit/test_runners.py` - added a fake K=4 bbox-native loader + 3 new tests; all pre-existing AquaPose tests unchanged
- `tests/unit/test_adapters.py` - added `TestWriteMotGtBbox` (3 tests)
- `tests/unit/test_posetrack_evaluate.py` (new) - real K=17 end-to-end smoke against `data/PoseTrack21`, module-skips if data/trackeval absent

## Decisions Made
- Renamed `run_oksort`/`run_keysort`'s positional params from `h5_path`/`camera` to `source`/`seq_name` — safe because every call site in the repo (tests, `sensitivity.py`, `run_all_trackers`) uses positional arguments only
- Kept `write_mot_gt` (AquaPose OBB writer) completely untouched; added `write_mot_gt_bbox` as a sibling function rather than parameterizing the existing one, minimizing regression risk to the already-passing AquaPose test suite
- `write_seqinfo`'s new `seq_length` parameter defaults to the old `len(frame_map)` behavior (verified AquaPose's frame_map is always contiguous 1..N, so `max(values) == len`), and `prepare_mot_directory_generic` always passes `max(frame_map.values())` explicitly — correct for both contiguous (AquaPose) and sparse-identity (PoseTrack21) frame_maps
- Installed `trackeval` from git (`pip install "git+https://github.com/JonathonLuiten/TrackEval.git"`) into the active environment so the K=17 smoke test runs for real rather than skipping

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] `write_seqinfo`'s `seqLength = len(frame_map)` broke TrackEval ingestion for PoseTrack21's sparse identity frame_map**
- **Found during:** Task 2 (writing the real K=17 smoke test)
- **Issue:** PoseTrack21's `frame_map` is an identity map over *labeled* frames only (e.g. `{1: 1, 5: 5, 9: 9, ..., 97: 97}`), so `len(frame_map)` (48) is far smaller than the actual max raw frame number used in gt.txt rows (97). TrackEval rejected the GT file with `TrackEvalException: Ground-truth data contains the following invalid timesteps ... 49, 50, ...` because those frame numbers exceeded the declared `seqLength`.
- **Fix:** Added an optional `seq_length` parameter to `write_seqinfo` (defaults to the old `len(frame_map)` behavior); `prepare_mot_directory_generic` now always passes `seq_length=max(frame_map.values())`, which is correct for both AquaPose's contiguous frame_map and PoseTrack21's sparse one.
- **Files modified:** `benchmarks/adapters.py`, `benchmarks/evaluate.py`
- **Verification:** `tests/unit/test_posetrack_evaluate.py` passes; AquaPose `test_evaluate.py`/`test_adapters.py` unaffected (20+ tests still pass)
- **Committed in:** `f874c20` (Task 2 commit)

**2. [Rule 3 - Blocking] Installed TrackEval `NumPy>=1.24` incompatibility (`np.float`/`np.bool`/`np.int` removed)**
- **Found during:** Task 2 (first real `run_trackeval` invocation in this repo's test history — prior `test_evaluate.py` never actually called `run_trackeval`)
- **Issue:** The last-released TrackEval package (2022, installed from the pinned git URL) references `np.float`, `np.bool`, and `np.int`, all removed as aliases in NumPy >=1.24 (this environment has NumPy 2.4.6). Calling `run_trackeval` raised `AttributeError: module 'numpy' has no attribute 'float'` (then `'int'`) deep inside TrackEval's dataset loader.
- **Fix:** Added a narrow compatibility shim at the top of `run_trackeval` that restores `np.float`/`np.bool`/`np.int` as aliases for the builtins if missing, scoped to the call (not module-level), so it doesn't silently change NumPy's global state anywhere else in the codebase.
- **Files modified:** `benchmarks/evaluate.py`
- **Verification:** `tests/unit/test_posetrack_evaluate.py::test_trackeval_ingests_k17_gt_and_tracker_output` passes, returning finite HOTA/MOTA/IDF1
- **Committed in:** `f874c20` (Task 2 commit)

---

**Total deviations:** 2 auto-fixed (both Rule 3 — blocking issues discovered while making the real TrackEval smoke test actually run, rather than skip). **Impact:** Both fixes were necessary preconditions for satisfying Phase 4 Success Criterion 3's K=17 half with a real (non-skipped) TrackEval run; no scope creep — no other TrackEval/NumPy compatibility surface was touched.

## Issues Encountered

None beyond the two auto-fixed deviations above (both resolved during Task 2 execution).

## User Setup Required

None — `trackeval` was installed directly into the active Python environment via pip (`pip install "git+https://github.com/JonathonLuiten/TrackEval.git"`). No `.env`/dashboard configuration needed. Note: `trackeval` is already declared in `pyproject.toml`'s `[project.optional-dependencies].benchmark` extra; it simply wasn't installed in this particular environment prior to this plan.

## Next Phase Readiness

- `benchmarks/runners.py`/`adapters.py`/`evaluate.py` are now K-agnostic at the plumbing level; Plan 04-03 (3D-POP loader, K=9) can reuse `run_oksort`/`run_keysort`'s bbox-native path, `write_mot_gt_bbox`, and `prepare_mot_directory_generic` directly without further runner changes
- The K=17 half of Phase 4 Success Criterion 3 ("MOTChallenge GT writer produces valid gt.txt ... and TrackEval ingests them without error") is now proven with a real, non-mocked, non-skipped test run
- No blockers. The NumPy/TrackEval compatibility shim and `seq_length` override are both generic fixes that will also benefit Plan 04-03's 3D-POP smoke test and Phase 7's full evaluation work

---
*Phase: 04-dataset-integration*
*Completed: 2026-07-21*

## Self-Check: PASSED

- FOUND: benchmarks/runners.py
- FOUND: benchmarks/adapters.py
- FOUND: benchmarks/evaluate.py
- FOUND: tests/unit/test_posetrack_evaluate.py
- FOUND: 0c07db1 (Task 1 commit)
- FOUND: f874c20 (Task 2 commit)
