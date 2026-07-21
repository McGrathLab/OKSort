---
phase: 04-dataset-integration
plan: 03
subsystem: benchmark-data
tags: [3d-pop, mot-challenge, keypoint-loader, tdd, oks, trackeval, pandas]

# Dependency graph
requires:
  - phase: 04-dataset-integration (plan 01)
    provides: "benchmarks/posetrack_loader.py: SequenceInfo/load_sequences/iter_frames shape to mirror"
  - phase: 04-dataset-integration (plan 02)
    provides: "run_oksort(loader_module, n_keypoints)/write_mot_gt_bbox/prepare_mot_directory_generic generalized bbox-native path"
provides:
  - "benchmarks/pop3d_loader.py: load_sequences() + iter_frames() for 3D-POP per-camera K=9 sequences"
  - "3D-POP detection-dict contract identical to PoseTrack21's (keypoints, keypoint_conf, bbox, det_confidence, gt_track_id)"
  - "POP3D_KEYPOINT_NAMES constant (9 names, beak+nose distinct)"
  - "Reusable synthetic fixture builder (make_pop3d_fixture) proving the loader without the raw (undownloaded) 3D-POP dataset"
  - "K=9 half of Phase 4 Success Criterion 3: fixture -> gt.txt -> TrackEval ingestion smoke, passing (not skipped, since trackeval is installed)"
affects: [phase-05-detector-feeds, phase-07-evaluation]

# Tech tracking
tech-stack:
  added: ["pandas>=2.0 (new benchmark extra, imported lazily inside pop3d_loader functions)"]
  patterns:
    - "Column matching by name SUFFIX (endswith), never a hardcoded prefix, for datasets with unverified column-naming conventions"
    - "Synthetic-fixture-only validation with an explicit RESOLVE ON DOWNLOAD docstring block when the real dataset is unblocked-but-not-downloaded"
    - "Reusable fixture-builder helper shared across two test modules (loader unit tests + end-to-end evaluate smoke test)"

key-files:
  created:
    - benchmarks/pop3d_loader.py
    - tests/unit/test_pop3d_loader.py
    - tests/unit/test_pop3d_evaluate.py
  modified:
    - pyproject.toml

key-decisions:
  - "gt_track_id sources exclusively from Pop3DMetadata.csv's Subjects column order (stable string->int enumeration), never re-derived by tracking -- the bird-ID string itself IS the persistent identity"
  - "frame_map keys are raw_frame+1 (not a contiguous re-index) mapped to a contiguous position value, so both dense (no-gap) and gapped raw frame numbering are handled without dropping frames -- resolves Open Question 2's ambiguity without guessing"
  - "A bird is dropped from a frame's detection list only when BOTH its full keypoint block AND its bbox are non-finite/missing that frame; otherwise a zero bbox placeholder is used so partial data still yields a valid detection dict"
  - "pandas import is lazy (inside functions, not at module top) mirroring loader.py's h5py lazy-import pattern, so importing benchmarks.pop3d_loader itself doesn't require pandas until load_sequences/iter_frames are actually called"

patterns-established:
  - "Loaders for datasets whose exact column-naming convention is unverified (unverified prefix, but confirmed suffix) should match by endswith(), not a hardcoded full column name"

requirements-completed: [DATA-05, DATA-06]

# Metrics
duration: 35min
completed: 2026-07-21
---

# Phase 4 Plan 03: 3D-POP Loader (K=9) Summary

**3D-POP per-camera K=9 pigeon-keypoint loader (`benchmarks/pop3d_loader.py`) validated against a synthetic fixture (no raw dataset downloaded), reusing the generalized bbox-native runner/writer path to pass a real (non-skipped) K=9 gt.txt-to-TrackEval smoke test.**

## Performance

- **Duration:** 35 min
- **Started:** 2026-07-21T17:15:00Z
- **Completed:** 2026-07-21T17:50:00Z
- **Tasks:** 3
- **Files modified:** 4 (3 created, 1 modified)

## Accomplishments
- `benchmarks/pop3d_loader.py` parses 3D-POP's wide-format per-camera CSVs (`Dataset/Pop3DMetadata.csv` + `Annotation/{Sequence}-Cam{N}-{Keypoint2D,BBox}.csv`) into the same detection-dict contract as `posetrack_loader.py`, filtered to multi-bird groups (IndividualNum in {2,5,10}), with each of the 4 camera views exposed as a separate 2D sequence
- Column matching is by name SUFFIX (`endswith`), never a hardcoded prefix -- `test_prefix_independence` proves parsing is identical whether the (unverified) real body-keypoint prefix is `"bd_"` or something else entirely
- NaN/missing keypoints become `keypoint_conf=0.0` at a safe `(0.0, 0.0)` coordinate; present keypoints get `conf=1.0`; identity is the stable `Subjects` string -> int enumeration (no re-tracking)
- A reusable `make_pop3d_fixture(root, body_prefix=...)` helper is shared between `test_pop3d_loader.py` (unit tests) and `test_pop3d_evaluate.py` (end-to-end smoke), avoiding duplication
- The K=9 half of Phase 4 Success Criterion 3 is proven with a real (installed) trackeval run: a fixture sequence flows `run_oksort` -> `prepare_mot_directory_generic`/`write_mot_gt_bbox` -> `run_trackeval`, ingesting a valid K=9 `gt.txt` (same 9-comma-field MOT row shape as the K=17 case) and returning finite HOTA/MOTA/IDF1
- The 3 format open questions from RESEARCH.md (body-keypoint prefix, frame contiguity, occlusion-vs-NaN) are documented verbatim in a `RESOLVE ON DOWNLOAD` module-docstring block in `pop3d_loader.py`, each paired with the mitigation actually implemented (suffix matching, gap-tolerant `frame_map`, NaN->conf-0 default) -- flagged honestly rather than silently assumed as settled fact

## Task Commits

Each task was committed atomically:

1. **Task 1: Add pandas benchmark extra + build the synthetic fixture and failing tests (TDD RED)** - `344e1ce` (test)
2. **Task 2: Implement pop3d_loader.py against the fixture (TDD GREEN)** - `0e55479` (feat)
3. **Task 3: End-to-end K=9 TrackEval ingestion smoke test on the fixture** - `dec31b0` (feat)

**Plan metadata:** (pending -- this commit)

## Files Created/Modified
- `benchmarks/pop3d_loader.py` - 3D-POP K=9 loader: `SequenceInfo`, `load_sequences()`, `iter_frames()`, `POP3D_KEYPOINT_NAMES`, `N_KEYPOINTS`; `RESOLVE ON DOWNLOAD` docstring block
- `tests/unit/test_pop3d_loader.py` - 12 tests against a synthetic fixture built in `tmp_path`; exposes reusable `make_pop3d_fixture()` + `SEQ_NAME` constant
- `tests/unit/test_pop3d_evaluate.py` - K=9 end-to-end smoke (fixture -> gt.txt -> TrackEval), `importorskip("trackeval")`-guarded + `pytest.mark.slow`
- `pyproject.toml` - added `pandas>=2.0` to `[project.optional-dependencies].benchmark`

## Decisions Made
- `gt_track_id` sources exclusively from the metadata `Subjects` column's semicolon-split order -- the bird-ID string itself is the persistent GT identity across the whole sequence (no remapping/tracking needed beyond a stable enumeration), per the locked CONTEXT.md decision and RESEARCH.md's "Don't Hand-Roll" guidance
- `frame_map` keys are `raw_frame + 1` mapped to a contiguous position (not necessarily equal to the key), so the loader is correct whether or not 3D-POP's real CSV frame numbering has gaps (Open Question 2) -- this generalizes both the dense case (this fixture) and a hypothetical gapped case without further code changes
- A bird detection is only dropped from a frame when both its keypoint block and bbox are entirely missing; a bird with partial keypoint data but a valid bbox (or vice versa) still yields a detection dict, keeping the loader tolerant of partial real-world data
- pandas is imported lazily inside `pop3d_loader.py`'s functions (not at module top), consistent with `loader.py`'s existing h5py lazy-import pattern, so merely importing the module doesn't require the benchmark extra

## Deviations from Plan

None - plan executed exactly as written. `run_oksort`'s actual signature (from Plan 04-02) is `run_oksort(source, seq_name, *, loader_module=None, n_keypoints=None, ...)` rather than the plan's shorthand `run_oksort(pop3d_loader, seq, n_keypoints=9)`; `test_pop3d_evaluate.py` calls it with the correct keyword form (`run_oksort(fixture_root, seq_name, loader_module=pop3d_loader, n_keypoints=9, ...)`), matching the pattern already established in `test_posetrack_evaluate.py` -- this is a plan-shorthand vs. actual-signature clarification, not a deviation requiring a rule.

## Issues Encountered

None. `trackeval` was already installed in this environment from Plan 04-02, so the K=9 smoke test runs for real (not skipped) on the first attempt.

## User Setup Required

None - no external service configuration required. `pandas` was installed directly into the active Python environment (`python -m pip install "pandas>=2.0"`); no `.env`/dashboard configuration needed.

## Next Phase Readiness

- Phase 4 is now complete: PoseTrack21 (K=17, Plan 01) and 3D-POP (K=9, Plan 03) loaders both exist, sharing the same detection-dict contract; `runners.py`/`adapters.py`/`evaluate.py` (Plan 02) are K-agnostic at the plumbing level and validated end-to-end for both K=17 and K=9 via real/fixture TrackEval smoke tests
- Phase 4 Success Criterion 3 is now fully satisfied: the MOTChallenge GT writer produces valid `gt.txt` for both K=9 and K=17 sequences and TrackEval ingests both without error
- Blocker carried forward (not a Phase 4 blocker): the raw 3D-POP dataset itself is still not downloaded (`posetrack.net`/`edmond.mpdl.mpg.de` unreachable from this sandbox). The loader is validated only against the synthetic fixture; the 3 RESOLVE ON DOWNLOAD open questions (body-keypoint prefix, frame contiguity, occlusion-vs-NaN) should be checked against a real `*-Keypoint2D.csv` on the first real run, per the module docstring
- Real detector feeds with graduated confidence (Phase 5) and keypoint-HOTA computation (Phase 7) both build directly on this loader's `(K,2)`/`keypoint_conf (K,)` contract

---
*Phase: 04-dataset-integration*
*Completed: 2026-07-21*

## Self-Check: PASSED

- FOUND: benchmarks/pop3d_loader.py
- FOUND: tests/unit/test_pop3d_loader.py
- FOUND: tests/unit/test_pop3d_evaluate.py
- FOUND: 344e1ce (Task 1 commit)
- FOUND: 0e55479 (Task 2 commit)
- FOUND: dec31b0 (Task 3 commit)
