# Milestones — OKSort

## v1.0 — Core Tracker & Benchmark Harness

**Shipped:** 2026-04-20 (beta)
**Phases:** 1-3 (9 plans + 2 quick tasks) | **Tests:** 211/211 green
**Git range:** `947422b` (2026-03-24) → beta release (`732af71`, 2026-04-20)
**Audit:** ✅ passed — see `milestones/v1.0-MILESTONE-AUDIT.md`

### Delivered

Pip-installable keypoint-based multi-object tracker (numpy + scipy core) that associates on OKS + OCM heading instead of bbox IoU, with a full benchmark harness.

### Key Accomplishments

1. OKS/OCM cost + gating and a 4K constant-velocity Kalman filter for arbitrary keypoint skeletons (Phase 1)
2. Full two-phase matching loop with tentative→confirmed→lost→deleted lifecycle, ORU/OCR occlusion recovery, and merger detection (Phase 2)
3. Clean public API: `KeypointTracker(n_keypoints=K).update(detections) -> list[Track]` (Phase 2)
4. Benchmark harness: AquaPose HDF5 loader, boxmot competitors, HOTA/MOTA/IDF1 via TrackEval, CSV-backed figures, sigma sensitivity (Phase 3)
5. KeySORT baseline tracker + beta release (README, pyproject) — quick tasks
6. Validated on AquaPose fish (K=6): OKSort leads all competitors on HOTA/MOTA/IDF1

### Archive

- `milestones/v1.0-ROADMAP.md`
- `milestones/v1.0-REQUIREMENTS.md`
- `milestones/v1.0-MILESTONE-AUDIT.md`

---

## v2.0 — Extended Benchmarking (planned)

Publication-grade cross-domain evaluation. Primary target: **PoseTrack21** (human, K=17); candidate animal set (3D-POP K=9 or APT-36K K=17). Deferred v1 items: BENCH-07, BENCH-08, UTIL-01, UTIL-02.

*To be scoped via `/gsd:new-milestone`.*
