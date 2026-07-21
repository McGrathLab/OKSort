---
phase: 04-dataset-integration
verified: 2026-07-21T00:00:00Z
status: passed
score: 3/3 must-haves verified
---

# Phase 4: Dataset Integration Verification Report

**Phase Goal:** Load PoseTrack21 (human, K=17) and 3D-POP (pigeon, K=9) into the benchmark harness as per-frame detections carrying keypoints, per-keypoint confidence, scale, and cross-frame identity GT, and generalize the MOTChallenge GT/tracker adapters to arbitrary K.
**Verified:** 2026-07-21
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | PoseTrack21 loader yields per-frame detections with K=17 keypoints, per-keypoint confidence, scale (derivable from bbox), and identity GT for a sample sequence | ✓ VERIFIED | `benchmarks/posetrack_loader.py` `load_sequences()`/`iter_frames()` parse real on-disk `data/PoseTrack21/posetrack_mot/mot/val/` (present on this machine); yields dicts with `keypoints (17,2)`, `keypoint_conf (17,)` binary, `bbox [x1,y1,x2,y2]`, `det_confidence=1.0`, `gt_track_id` sourced from MOT `gt.txt` id column. 11 tests in `tests/unit/test_posetrack_loader.py` run against the real `000342_mpii_test` sequence (not skipped — data present) and pass. |
| 2 | 3D-POP loader yields per-camera per-frame 2D keypoints (K=9) with persistent track IDs and bounding boxes | ✓ VERIFIED | `benchmarks/pop3d_loader.py` `load_sequences()`/`iter_frames()` parse per-camera wide-format CSVs into the identical detection-dict contract, K=9, `gt_track_id` from stable `Subjects` string->int enumeration, bbox from BBox CSV (not keypoint extent). Validated against a synthetic fixture (raw 3D-POP dataset intentionally not downloaded — deferred to Phase 5 per CONTEXT.md/STATE.md; this is a documented scope boundary, not a gap). 12 tests in `tests/unit/test_pop3d_loader.py` pass, including `test_prefix_independence` proving suffix-based column matching. |
| 3 | MOTChallenge GT writer produces valid gt.txt for both K=9 and K=17 sequences and TrackEval ingests them without error | ✓ VERIFIED | `benchmarks/adapters.py::write_mot_gt_bbox` + `benchmarks/evaluate.py::prepare_mot_directory_generic`/`run_trackeval` generalize the writer/eval glue. `tests/unit/test_posetrack_evaluate.py` (K=17, real PoseTrack21 sequence) and `tests/unit/test_pop3d_evaluate.py` (K=9, synthetic fixture) both actually RAN (trackeval is installed in this environment — not skipped) and passed, each asserting finite HOTA/MOTA/IDF1 from a real TrackEval ingestion. |

**Score:** 3/3 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `benchmarks/posetrack_loader.py` | PoseTrack21 val-split loader (load_sequences + iter_frames) + POSETRACK_KEYPOINT_NAMES | ✓ VERIFIED | 223 lines; exports `load_sequences`, `iter_frames`, `SequenceInfo`, `POSETRACK_KEYPOINT_NAMES`, `N_KEYPOINTS`. Non-COCO keypoint order documented and locked. |
| `tests/unit/test_posetrack_loader.py` | Unit tests against real data, sequence `000342_mpii_test` | ✓ VERIFIED | Contains `000342_mpii_test`; 11 tests, all pass against real on-disk data. |
| `benchmarks/runners.py` | K-parameterized run_oksort/run_keysort with bbox-native path | ✓ VERIFIED | `n_keypoints: int | None = None` param on both functions; resolves to 6 only when `None` (AquaPose back-compat); no unconditional hardcoded `n_keypoints = 6` remains in the code path. bbox-vs-OBB branch keyed on `"bbox" in det`. `run_keysort` raises `ValueError` for non-fish K without explicit topology (no silent fallback). |
| `benchmarks/adapters.py` | bbox-native GT writer reading 'bbox'+'gt_track_id' | ✓ VERIFIED | `write_mot_gt_bbox` (line 127) added as sibling to untouched `write_mot_gt`; reads `det["bbox"]`/`det["gt_track_id"]`; `write_seqinfo` gained `seq_length` override for sparse frame_maps. |
| `benchmarks/evaluate.py` | Per-dataset MOT-directory prep with loader-module generalization | ✓ VERIFIED | `prepare_mot_directory_generic` (line 61) is the generalized entry point; `prepare_mot_directory` (line 134) delegates to it for AquaPose back-compat; `run_trackeval` (line 209) includes a NumPy>=1.24 compat shim. |
| `tests/unit/test_posetrack_evaluate.py` | K=17 end-to-end TrackEval smoke | ✓ VERIFIED | Present; not skipped (data + trackeval both present); asserts finite HOTA/MOTA/IDF1. |
| `benchmarks/pop3d_loader.py` | 3D-POP per-camera K=9 loader | ✓ VERIFIED | 340 lines; exports `load_sequences`, `iter_frames`, `POP3D_KEYPOINT_NAMES` (9), `N_KEYPOINTS`, `SequenceInfo`. `RESOLVE ON DOWNLOAD` docstring block documents 3 open format questions per CONTEXT.md scope boundary. |
| `tests/unit/test_pop3d_loader.py` | Fixture-driven unit tests | ✓ VERIFIED | Contains `endswith`; 12 tests including prefix-independence, NaN-safe-conf, bbox-from-CSV. |
| `tests/unit/test_pop3d_evaluate.py` | K=9 end-to-end TrackEval smoke (fixture) | ✓ VERIFIED | Contains `trackeval`; not skipped (trackeval installed); passes. |
| `pyproject.toml` | pandas added to benchmark extra | ✓ VERIFIED | `pandas>=2.0` present in `[project.optional-dependencies].benchmark`. |

### Key Link Verification

| From | To | Via | Status | Details |
|------|-----|-----|--------|---------|
| `posetrack_loader.py` | `data/PoseTrack21/.../gt/{gt.txt,gt_kpts.txt}` | join by (frame,id) key | ✓ WIRED | `_parse_seq` builds `gt_by_key`/`kpts_by_key` dicts keyed by `(frame, obj_id)` tuples; joined by key, not row position, per plan requirement. |
| PoseTrack21 detection dict | `runners.py` bbox-native path | shared `bbox`/`keypoint_conf`/`gt_track_id` keys | ✓ WIRED | `runners.py` line 90: `if "bbox" in det:` branches to `det["bbox"]` unpacking; used consistently at lines 90, 152, 461. |
| `runners.py` bbox-native path | `posetrack_loader.iter_frames` detection dict | `det["bbox"]`, scale=sqrt(area) | ✓ WIRED | Confirmed via grep + passing `test_posetrack_evaluate.py`/`test_runners.py` bbox-path tests. |
| `adapters.py` bbox GT writer | TrackEval `MotChallenge2DBox` ingestion | `write_mot_gt_bbox` -> frame,id,x,y,w,h rows | ✓ WIRED | End-to-end smoke tests (both K=17 and K=9) call `write_mot_gt_bbox` via `prepare_mot_directory_generic`, then `run_trackeval`, and assert successful, non-erroring ingestion with finite metrics. |
| `pop3d_loader.py` | `runners.py` bbox-native path | same detection-dict contract | ✓ WIRED | `test_pop3d_evaluate.py` calls `run_oksort(fixture_root, seq_name, loader_module=pop3d_loader, n_keypoints=9, ...)` and passes. |
| `Pop3DMetadata.csv` Subjects column | `gt_track_id` | stable bird-ID string -> int enumeration | ✓ WIRED | `id_map = {bird: idx + 1 for idx, bird in enumerate(subjects)}` in `pop3d_loader.py`; `test_identity_from_subjects` passes. |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|--------------|-------------|-------------|--------|----------|
| DATA-04 | 04-01 | PoseTrack21 loader — per-frame detections (K=17 keypoints, keypoint_conf, scale, det_confidence) with cross-frame identity GT | ✓ SATISFIED | `benchmarks/posetrack_loader.py` + 11 passing tests against real data. |
| DATA-05 | 04-03 | 3D-POP loader — per-camera 2D keypoints (K=9) with cross-frame track IDs and bounding boxes | ✓ SATISFIED | `benchmarks/pop3d_loader.py` + 12 passing fixture tests (raw dataset deferred to Phase 5 by design). |
| DATA-06 | 04-02, 04-03 | Generalize MOTChallenge GT/tracker adapters for arbitrary K (K=6/9/17) | ✓ SATISFIED | `runners.py` parameterized, `write_mot_gt_bbox` added, `prepare_mot_directory_generic` added; K=17 (real data) and K=9 (fixture) TrackEval smoke tests both pass without skipping. |

No orphaned requirements found — REQUIREMENTS.md maps DATA-04/05/06 to Phase 4 exclusively, and all three appear in plan frontmatter and are marked `[x]` Complete.

### Anti-Patterns Found

None. Grep for TODO/FIXME/XXX/HACK/PLACEHOLDER/"coming soon" across all five phase-modified files returned no matches.

### Human Verification Required

None. All success criteria are automatable and were verified by running the actual test suite (not skipped — both PoseTrack21 real data and TrackEval are present/installed in this environment), plus static code inspection confirming no hardcoded K=6 remains in the generalized code path and that all key links are wired (not merely present as unused artifacts).

### Gaps Summary

No gaps found. All three phase success criteria are met with real (non-mocked, non-skipped) evidence:
- 244/244 unit tests pass (`python -m pytest tests/unit/ -q`).
- The 27 phase-specific tests (posetrack_loader, pop3d_loader, pop3d_evaluate, posetrack_evaluate) all pass, including the K=17 real-data TrackEval smoke test and the K=9 fixture-based TrackEval smoke test — neither skipped, since `data/PoseTrack21/` is present and `trackeval`/`pandas` are installed.
- `ruff check` is clean on all five modified/created benchmark modules.
- The 3D-POP raw-data gap (not yet downloaded) is an intentional, documented scope boundary per `04-CONTEXT.md` (deferred to Phase 5's machine swap), not a Phase 4 gap — the loader and full pipeline are proven correct against a synthetic fixture with format open-questions explicitly flagged in a `RESOLVE ON DOWNLOAD` docstring block for later confirmation.

---

*Verified: 2026-07-21*
*Verifier: Claude (gsd-verifier)*
