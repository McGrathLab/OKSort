# Requirements: OKSort — v2.0 Extended Benchmarking

**Defined:** 2026-07-21
**Core Value:** Accurate multi-object tracking via full pose geometry — the tracker must work with arbitrary keypoint skeletons and outperform bbox-based trackers on noisy keypoint data.

## v2 Requirements

Publication-grade cross-domain benchmarking of the v1.0 tracker. Each maps to a roadmap phase.

### Dataset Integration

- [x] **DATA-04**: PoseTrack21 loader — per-sequence COCO JSON → per-frame detections (K=17 keypoints, keypoint_conf, scale, det_confidence) with cross-frame identity GT
- [x] **DATA-05**: 3D-POP loader — per-camera 2D keypoints (K=9) with cross-frame track IDs and bounding boxes
- [x] **DATA-06**: Generalize MOTChallenge GT/tracker adapters for arbitrary K (K=6/9/17), reusing the existing writers

### Detection Feed

- [ ] **FEED-01**: Generate the PoseTrack21 detection feed from an off-the-shelf human pose estimator (YOLO11-pose or RTMPose) as (K,2)+per-keypoint confidence
- [ ] **FEED-02**: Generate the 3D-POP detection feed from 3D-MuPPET's pretrained pigeon pose estimator as (K,2)+per-keypoint confidence
- [ ] **FEED-03**: Feed an identical shared detection set to OKSort and all competitor trackers, per dataset

### Evaluation & Analysis

- [ ] **BENCH-07**: Benchmark OKSort and competitors on PoseTrack21 and 3D-POP (activates the deferred "datasets beyond fish")
- [ ] **BENCH-09**: Compute keypoint-HOTA via the PoseTrack21 eval fork alongside box HOTA/MOTA/IDF1
- [ ] **BENCH-08**: Per-sequence metric breakdown with statistical significance testing across trackers

### Utilities

- [ ] **UTIL-02**: Sigma-estimation utility — learn per-keypoint OKS sigmas from annotation data

## Future Requirements

Deferred beyond v2.0.

### Utilities
- **UTIL-01**: Gap interpolation (linear for temporal gaps, PCHIP for low-confidence keypoints)

### Extended Benchmarking
- **BENCH-10**: Additional animal datasets (APT-36K K=17, 3D-ZeF zebrafish) for broader cross-domain coverage

## Out of Scope

| Feature | Reason |
|---------|--------|
| Training a pose detector from scratch | Use pretrained/off-the-shelf estimators (YOLO11-pose, RTMPose, 3D-MuPPET); detector quality is not the contribution |
| ReID / appearance features | Violates numpy+scipy core constraint; orthogonal to geometric-purity value |
| 3D tracking / multi-camera association | 3D-POP used per-camera in 2D only; 3D association is a different problem |
| New datasets beyond PoseTrack21 + 3D-POP | Two well-chosen cross-domain sets (human K=17, bird K=9) suffice for the generality claim; more deferred to BENCH-10 |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-04 | Phase 4 | Complete |
| DATA-05 | Phase 4 | Complete |
| DATA-06 | Phase 4 | Complete |
| FEED-01 | Phase 5 | Pending |
| FEED-02 | Phase 5 | Pending |
| FEED-03 | Phase 5 | Pending |
| UTIL-02 | Phase 6 | Pending |
| BENCH-07 | Phase 7 | Pending |
| BENCH-09 | Phase 7 | Pending |
| BENCH-08 | Phase 7 | Pending |

**Coverage:**
- v2 requirements: 10 total
- Mapped to phases: 10
- Unmapped: 0 ✓

---
*Requirements defined: 2026-07-21*
*Last updated: 2026-07-21 after v2.0 milestone kickoff*
