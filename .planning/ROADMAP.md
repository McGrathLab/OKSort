# Roadmap: OKSort

## Overview

OKSort is built in three phases that enforce a strict dependency order: the mathematical building blocks (types, cost functions, Kalman filter) must be correct and fully unit-testable before the tracker loop can use them, the tracker engine must produce reliable track outputs before benchmarking can measure them, and the benchmark harness closes the loop with metrics and calibration validation.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Core Types & Math** - Building blocks — OKS/OCM cost functions, Kalman filter, sigmas; fully unit-testable without a tracker loop (completed 2026-03-24)
- [ ] **Phase 2: Tracker Engine** - Two-phase matching, track lifecycle, ORU/OCR, merger detection, public API, packaging
- [x] **Phase 3: Benchmark Harness** - HDF5 data loading, competitor execution, HOTA/MOTA/IDF1, CSV + figure export, sigma sensitivity analysis (completed 2026-03-24)

## Phase Details

### Phase 1: Core Types & Math
**Goal**: All mathematical building blocks — input types, OKS cost matrix, OCM cost matrix, combined cost, gating, and the Kalman filter — are implemented and pass unit tests for arbitrary K without running a tracker loop
**Depends on**: Nothing (first phase)
**Requirements**: CORE-01, CORE-02, CORE-03, CORE-04, CORE-05, CORE-06, KF-01, KF-02, KF-03
**Success Criteria** (what must be TRUE):
  1. OKS cost matrix values change when per-keypoint sigmas are overridden, confirmed by unit test for K=4, K=6, and K=17
  2. OCM cost is zero when heading vectors are parallel and non-zero when perpendicular, confirmed by unit test
  3. Gating sets cost matrix entries to infinity when pairs exceed max distance or cost threshold, confirmed by unit test
  4. Kalman filter predict/update/state round-trip is lossless under identity noise, confirmed by unit test for arbitrary K
  5. Measurement noise R entries scale inversely with per-keypoint detection confidence, confirmed by unit test
**Plans**: 3 plans
- [ ] 01-01-PLAN.md — Detection dataclass, sigma validation, numpy/scipy deps (Wave 1)
- [ ] 01-02-PLAN.md — KeypointKalmanFilter with predict/update/state serialization (Wave 1)
- [ ] 01-03-PLAN.md — OKS, OCM, combined cost, and gating functions (Wave 2)

### Phase 2: Tracker Engine
**Goal**: A pip-installable `oksort` package (numpy + scipy only) that runs the full two-phase matching loop, enforces the track lifecycle state machine, applies ORU/OCR recovery, detects mergers, and exposes a clean public API
**Depends on**: Phase 1
**Requirements**: TRK-01, TRK-02, TRK-03, TRK-04, TRK-05, TRK-06, TRK-07, TRK-08, PKG-01, PKG-02
**Success Criteria** (what must be TRUE):
  1. A caller can `pip install oksort` and run `KeypointTracker(n_keypoints=K).update(detections)` with any K without importing numpy or scipy themselves
  2. The tracker correctly assigns persistent integer IDs across frames when tested with synthetic K=4, K=6, and K=17 detection sequences
  3. After an object is occluded and reappears, the tracker re-assigns the same ID (ORU/OCR recovery visible in test output)
  4. When two confirmed tracks move within merger_distance of each other, both are flagged as merger state and given extended max_age
  5. All tracker parameters (max_age, n_init, det_thresh, lambda_ocm, merger_distance, etc.) are configurable at init with documented defaults
**Plans**: 3 plans
- [ ] 02-01-PLAN.md — TrackState enum, Track dataclass, Detection.det_confidence (Wave 1)
- [ ] 02-02-PLAN.md — Internal _Track state machine with ORU/OCR recovery (Wave 2, TDD)
- [ ] 02-03-PLAN.md — KeypointTracker public API with two-phase matching and merger detection (Wave 3, TDD)

### Phase 3: Benchmark Harness
**Goal**: A benchmark harness in `benchmarks/` that loads AquaPose HDF5 data, runs OKSort and boxmot competitors (ByteTrack, OC-SORT, StrongSORT), computes HOTA/MOTA/IDF1 via TrackEval, exports per-sequence CSVs and matplotlib figures, and produces a sigma sensitivity report
**Depends on**: Phase 2
**Requirements**: DATA-01, DATA-02, DATA-03, BENCH-01, BENCH-02, BENCH-03, BENCH-04, BENCH-05, BENCH-06
**Success Criteria** (what must be TRUE):
  1. The HDF5 loader reads all cameras from `gt_2d_tracking.h5` and yields per-frame detection dicts with keypoints, keypoint_conf, obb_points, obb_angle, and det_confidence
  2. Running the benchmark produces a numeric HOTA score for OKSort and each competitor tracker on the same detection data
  3. A side-by-side visualization of tracker outputs can be generated for any sequence frame range
  4. Each benchmark figure has a corresponding CSV file with the underlying data that can reproduce the figure independently
  5. Installing the core `oksort` package does not pull in boxmot, h5py, matplotlib, or TrackEval as runtime dependencies
  6. A sigma sensitivity report shows HOTA scores for OKSort across at least three sigma configurations, demonstrating which keypoints are most influential
**Plans**: 3 plans
- [ ] 03-01-PLAN.md — HDF5 loader, OBB-to-bbox, MOTChallenge adapters, benchmark extras (Wave 1)
- [ ] 03-02-PLAN.md — Tracker runners (OKSort + boxmot) and TrackEval metric computation (Wave 2)
- [ ] 03-03-PLAN.md — Figure generation, CSV export, sigma sensitivity analysis (Wave 3)

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Core Types & Math | 0/3 | Complete    | 2026-03-24 |
| 2. Tracker Engine | 0/3 | Not started | - |
| 3. Benchmark Harness | 0/TBD | Complete    | 2026-03-24 |
