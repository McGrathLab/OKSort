---
gsd_state_version: 1.0
milestone: v2.0
milestone_name: Extended Benchmarking
status: planning
last_updated: "2026-07-21"
progress:
  total_phases: 4
  completed_phases: 1
  total_plans: 3
  completed_plans: 3
previous_milestones:
  - version: v1.0
    name: Core Tracker & Benchmark Harness
    shipped: "2026-04-20"
    phases: 3
    plans: 9
    status: shipped
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-07-21)

**Core value:** Accurate multi-object tracking via full pose geometry — the tracker must work with arbitrary keypoint skeletons and outperform bbox-based trackers on noisy keypoint data.
**Current focus:** v2.0 Extended Benchmarking — not yet scoped (`/gsd:new-milestone`)

## Current Position

Milestone: v2.0 Extended Benchmarking
Phase: 4 — Dataset Integration (complete)
Plan: 03 of 3 complete
Status: 04-03 (3D-POP loader, K=9, fixture-based) complete; Phase 4 complete, ready for Phase 5 planning
Last activity: 2026-07-21 — Completed 04-03-PLAN.md (3D-POP loader + K=9 TrackEval fixture smoke)

Progress: [████░░░░░░] v1.0 shipped · v2.0 Phase 4: 3/3 plans complete (Phase 4 done)

## Accumulated Context

### Decisions

Full decision log in PROJECT.md Key Decisions table. Recent:

- v1.0 shipped: OKS+OCM keypoint tracker (numpy+scipy core) + benchmark harness, validated on AquaPose fish (leads all box-based competitors).
- [2026-07-21] PoseTrack21 chosen as v2.0 primary benchmark dataset — only public candidate with MOT-format IDs + per-object keypoints + a keypoint-HOTA evaluator; MIT license. Format verified against the repo.
- [2026-07-21] `.planning/` made a consistently local-only workspace (untracked from git; 17 legacy tracked files removed via `git rm --cached`).
- [2026-07-21] **REVERSED the above:** `.planning/` is now version-controlled again (removed from .gitignore, re-committed) so GSD state travels across machines for the Phase 5 hardware swap. `data/` and `.claude/` remain gitignored — the large datasets/annotations must never be committed.
- [2026-07-21] 04-01: PoseTrack21 loader parses `gt.txt`/`gt_kpts.txt` with stdlib `csv` (no pandas), joining by (frame, id) key; `gt_track_id` sources exclusively from MOT `gt.txt` id column (never COCO JSON `track_id`, a separate ID space).
- [2026-07-21] 04-02: runners.py generalized (loader_module + n_keypoints) with a bbox-native path added alongside the unchanged AquaPose OBB path; write_seqinfo gained a seq_length override and run_trackeval a NumPy>=1.24 compat shim to make the real K=17 TrackEval smoke pass.
- [2026-07-21] 04-03: 3D-POP loader (`benchmarks/pop3d_loader.py`) parses per-camera wide-format CSVs, validated only against a synthetic fixture (raw dataset not downloaded); column matching by name suffix (endswith), gt_track_id from Subjects order, K=9 fixture proven end-to-end through TrackEval via the same generalized writer/runner path as K=17. Phase 4 (Dataset Integration) is now complete.

### Pending Todos

None.

### Blockers/Concerns

- [v2.0] PoseTrack21 **annotations downloaded** (2026-07-21) to `data/PoseTrack21/` — 170 val MOT seqs + COCO JSONs, verified. Phase 4 unblocked. Token = annotations-zip password, reusable, not needed for images.
- [v2.0] 3D-POP not yet downloaded (free, no gate). Annotations-only (small, Phase 4) can be grabbed from Edmond; full 4K video (Phase 5) is huge. NOTE: `posetrack.net` and `edmond.mpdl.mpg.de` are NOT reachable from the dev sandbox (only GitHub is) — those downloads must run on the user's machine. Phase 4's 3D-POP loader was validated fixture-only (04-03); the 3 RESOLVE ON DOWNLOAD open questions (body-keypoint column prefix, frame contiguity, occlusion-vs-NaN) in `benchmarks/pop3d_loader.py` should be checked against a real `*-Keypoint2D.csv` once downloaded.
- **[v2.0 Phase 5 — MACHINE SWAP PLANNED]** The large downloads are Phase-5-only and do not fit the current dev machine (~20 GB free): PoseTrack18 images ≈ **114 GB** (~230 GB peak during the script's total.tar step); 3D-POP full 4K video ≈ 100s of GB. **Plan: swap to a PC with a large drive before Phase 5.** Phase 4 (annotations only) completes on the current machine. Planning docs are now committed to git so the new machine can clone-and-continue GSD cleanly.
- [v2.0] Non-AquaPose datasets ship GT keypoints only (no detector confidence) → detection feed must be synthesized (pose estimator, e.g. YOLO11-pose/RTMPose, or GT-perturbation ablation).
- [v2.0] Stock TrackEval is box-only → keypoint-HOTA needs the PoseTrack21 eval fork; box-based HOTA via keypoint-extent works with the existing pipeline.
- [v2.0] boxmot ^16.0 lacks Python 3.13 support (carried from v1.0).
- [v2.0] `trackeval` (installed from the pinned git URL, last released 2022) is incompatible with NumPy >=1.24 (`np.float`/`np.bool`/`np.int` removed) — worked around with a narrow compatibility shim in `benchmarks/evaluate.py::run_trackeval`, scoped to that call only.

### Quick Tasks Completed (v1.0)

| # | Description | Date | Commit |
|---|-------------|------|--------|
| 1 | KeySORT baseline tracker for benchmarking | 2026-03-25 | 1881bbd |
| 2 | Beta release prep: README, pyproject, gitignore | 2026-04-20 | 732af71 |

## Session Continuity

Last session: 2026-07-21
Stopped at: Completed 04-03-PLAN.md (3D-POP loader, K=9 TrackEval fixture smoke). Phase 4 complete; ready for Phase 5 planning (machine swap required, see Blockers/Concerns).
Resume file: None
