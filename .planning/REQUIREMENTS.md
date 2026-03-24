# Requirements: OKSort

**Defined:** 2026-03-24
**Core Value:** Accurate multi-object tracking via full pose geometry — the tracker must work with arbitrary keypoint skeletons and outperform bbox-based trackers on noisy keypoint data.

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Core Types & Math

- [ ] **CORE-01**: Tracker accepts keypoints (K,2), keypoint_conf (K,), and a scale value (float) per detection, for arbitrary K
- [ ] **CORE-02**: OKS cost matrix computed from predicted and detected keypoints, weighted by per-keypoint confidence and normalized by object scale
- [ ] **CORE-03**: Per-keypoint sigmas default to uniform value (0.05) with user override via array or dict
- [ ] **CORE-04**: OCM cost matrix computed from heading vectors derived from user-specified keypoint index pair
- [ ] **CORE-05**: Combined cost = (1 - OKS) + lambda_ocm * (1 - OCM), with configurable lambda_ocm weight
- [ ] **CORE-06**: Gating: pairs exceeding max distance or cost threshold are set to infinity before assignment

### Kalman Filter

- [ ] **KF-01**: Constant-velocity Kalman filter with 4K-dimensional state (x,y + vx,vy per keypoint) for arbitrary K
- [ ] **KF-02**: Measurement noise R scaled by inverse of per-keypoint detection confidence
- [ ] **KF-03**: Kalman filter supports predict, update, and state get/set for serialization

### Tracker Engine

- [ ] **TRK-01**: Two-phase matching: high-confidence detections against all tracks (Phase 1), low-confidence detections against recently-active unmatched tracks (Phase 2)
- [ ] **TRK-02**: Track lifecycle: tentative → confirmed (after n_init hits) → lost (no match) → deleted (after max_age frames)
- [ ] **TRK-03**: Per-track unique integer ID assignment, monotonically incrementing
- [ ] **TRK-04**: ORU (observation-centric re-update): on re-association after coasting, restore pre-coast Kalman state and replay update
- [ ] **TRK-05**: OCR (observation-centric recovery): scan observation history ring buffer for high-OKS past observation to stabilize coasting tracks
- [ ] **TRK-06**: Merger detection: unmatched tracks within merger_distance of a matched track enter merger state with extended max_age
- [ ] **TRK-07**: Public API: `update(detections) -> list[Track]` where Track exposes id, keypoints, confidence, and state
- [ ] **TRK-08**: All tracker parameters (max_age, n_init, det_thresh, track_thresh, birth_thresh, base_r, lambda_ocm, match_cost_threshold, ocr_threshold, max_match_distance, merger_distance, merger_max_age, heading_indices) configurable at init

### Packaging

- [ ] **PKG-01**: pip-installable core module with only numpy and scipy as runtime dependencies
- [ ] **PKG-02**: Core module works with Python 3.11, 3.12, and 3.13

### Benchmark Data

- [ ] **DATA-01**: HDF5 loader reads AquaPose gt_2d_tracking.h5 format (per-camera groups with frame, gt_fish_id, keypoints, keypoint_conf, obb_points, obb_angle, det_confidence)
- [ ] **DATA-02**: Adapter converts OBB corners to axis-aligned bounding boxes for boxmot tracker inputs
- [ ] **DATA-03**: Adapter converts HDF5 detection data and ground-truth IDs to MOTChallenge format for TrackEval

### Benchmark Execution

- [ ] **BENCH-01**: Benchmark runner executes OKSort, ByteTrack, OC-SORT, and StrongSORT on the same detection data
- [ ] **BENCH-02**: Standard MOT metrics (HOTA, MOTA, IDF1) computed via TrackEval for each tracker
- [ ] **BENCH-03**: Visual comparison output showing side-by-side frame-level tracking results across trackers
- [ ] **BENCH-04**: Each benchmark figure saves underlying data as CSV for dissertation-quality regeneration
- [ ] **BENCH-05**: Benchmark harness dependencies (boxmot, h5py, matplotlib, TrackEval) kept in optional extras, not core
- [ ] **BENCH-06**: Per-tracker wall-clock timing reported alongside accuracy metrics

## v2 Requirements

### Utilities

- **UTIL-01**: Gap interpolation (linear for temporal gaps, PCHIP for low-confidence keypoints)
- **UTIL-02**: Sigma estimation utility to learn per-keypoint sigmas from annotation data

### Extended Benchmarking

- **BENCH-07**: Additional benchmark datasets beyond fish (e.g., COCO human pose)
- **BENCH-08**: Per-sequence metric breakdown and statistical significance testing

## Out of Scope

| Feature | Reason |
|---------|--------|
| ReID / appearance-based features | Violates numpy+scipy core constraint; orthogonal to geometric-purity value proposition |
| Training or learning components | Tracker is inference-only; no torch/tensorflow dependencies |
| 3D tracking or multi-camera association | Fundamentally different problem requiring camera calibration |
| Real-time video streaming | Adds heavy I/O deps (OpenCV); tracker operates on detection arrays |
| Auto-detection integration (YOLO) | Defeats modular insertion goal; callers bring their own detector |
| GUI / annotation tool | Not a tracker library responsibility |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| CORE-01 | Phase 1 | Done |
| CORE-02 | Phase 1 | Done |
| CORE-03 | Phase 1 | Done |
| CORE-04 | Phase 1 | Done |
| CORE-05 | Phase 1 | Done |
| CORE-06 | Phase 1 | Done |
| KF-01 | Phase 1 | Done |
| KF-02 | Phase 1 | Done |
| KF-03 | Phase 1 | Done |
| TRK-01 | Phase 2 | Pending |
| TRK-02 | Phase 2 | Pending |
| TRK-03 | Phase 2 | Pending |
| TRK-04 | Phase 2 | Pending |
| TRK-05 | Phase 2 | Pending |
| TRK-06 | Phase 2 | Pending |
| TRK-07 | Phase 2 | Pending |
| TRK-08 | Phase 2 | Pending |
| PKG-01 | Phase 2 | Pending |
| PKG-02 | Phase 2 | Pending |
| DATA-01 | Phase 3 | Pending |
| DATA-02 | Phase 3 | Pending |
| DATA-03 | Phase 3 | Pending |
| BENCH-01 | Phase 3 | Pending |
| BENCH-02 | Phase 3 | Pending |
| BENCH-03 | Phase 3 | Pending |
| BENCH-04 | Phase 3 | Pending |
| BENCH-05 | Phase 3 | Pending |
| BENCH-06 | Phase 3 | Pending |

**Coverage:**
- v1 requirements: 28 total
- Mapped to phases: 28
- Unmapped: 0 ✓

---
*Requirements defined: 2026-03-24*
*Last updated: 2026-03-24 after roadmap revision*
