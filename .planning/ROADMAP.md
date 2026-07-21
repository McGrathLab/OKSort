# Roadmap: OKSort

## Milestones

- ✅ **v1.0 Core Tracker & Benchmark Harness** — Phases 1-3 (shipped 2026-04-20) — see [milestones/v1.0-ROADMAP.md](milestones/v1.0-ROADMAP.md)
- 🚧 **v2.0 Extended Benchmarking** — Phases 4-7 (in progress)

## Phases

<details>
<summary>✅ v1.0 Core Tracker & Benchmark Harness (Phases 1-3) — SHIPPED 2026-04-20</summary>

- [x] Phase 1: Core Types & Math (3/3 plans) — completed 2026-03-24
- [x] Phase 2: Tracker Engine (3/3 plans) — completed 2026-03-24
- [x] Phase 3: Benchmark Harness (3/3 plans) — completed 2026-03-24

Full detail: [milestones/v1.0-ROADMAP.md](milestones/v1.0-ROADMAP.md)

</details>

### 🚧 v2.0 Extended Benchmarking (Phases 4-7)

- [x] **Phase 4: Dataset Integration** — loaders + adapters for PoseTrack21 (K=17) and 3D-POP (K=9) (completed 2026-07-21)
- [ ] **Phase 5: Detection Feed Generation** — real pose-estimator detections with confidence, shared across trackers
- [ ] **Phase 6: Sigma Estimation Utility** — learn per-keypoint OKS sigmas from annotation data
- [ ] **Phase 7: Cross-Domain Evaluation & Analysis** — box + keypoint HOTA, per-sequence significance testing

## Phase Details

### Phase 4: Dataset Integration
**Goal**: Load PoseTrack21 and 3D-POP into the harness — per-frame detections with keypoints, confidence, scale, and cross-frame identity GT — and generalize the MOTChallenge adapters for arbitrary K.
**Depends on**: Phase 3 (v1.0 harness)
**Requirements**: DATA-04, DATA-05, DATA-06
**Success Criteria**:
1. PoseTrack21 loader yields per-frame detections with K=17 keypoints, per-keypoint confidence, scale, and identity GT for a sample sequence
2. 3D-POP loader yields per-camera per-frame 2D keypoints (K=9) with persistent track IDs and bounding boxes
3. MOTChallenge GT writer produces valid gt.txt for both K=9 and K=17 sequences and TrackEval ingests them without error

**Plans:** 3/3 plans complete
Plans:
- [x] 04-01-PLAN.md — PoseTrack21 loader (K=17, val split, labeled-frames-only, bbox contract)
- [x] 04-02-PLAN.md — Generalize runners/adapters/evaluate for arbitrary K + real K=17 TrackEval smoke
- [x] 04-03-PLAN.md — 3D-POP loader (K=9, fixture-based, resolve-on-download open questions)

### Phase 5: Detection Feed Generation
**Goal**: Produce realistic (K,2)+per-keypoint-confidence detection feeds from real pose estimators — off-the-shelf human (PoseTrack21) and 3D-MuPPET pretrained pigeon (3D-POP) — and share one detection set across all trackers per dataset.
**Depends on**: Phase 4
**Requirements**: FEED-01, FEED-02, FEED-03
**⚠ Environment / machine swap**: This phase requires the large image/video downloads — PoseTrack18 images ≈114 GB (~230 GB peak during extraction) and the 3D-POP 4K corpus (100s of GB). The current dev machine has ~20 GB free, so **execute this phase on a PC with a large drive** (or external drive). Planning docs are committed to git — clone the repo on that machine to continue GSD seamlessly. `posetrack.net`/Edmond are unreachable from the dev sandbox, so downloads run on the user's machine regardless.
**Success Criteria**:
1. Running YOLO11-pose/RTMPose on a PoseTrack21 sequence yields (K=17,2)+per-keypoint confidence detections in the harness format
2. Running 3D-MuPPET's pretrained pigeon estimator on a 3D-POP sequence yields (K=9,2)+confidence detections
3. The identical detection set is consumed by both OKSort and the boxmot competitors for each dataset

### Phase 6: Sigma Estimation Utility
**Goal**: A utility that learns per-keypoint OKS sigmas from annotation data, usable via OKSort's existing `sigmas` parameter.
**Depends on**: Phase 4 (annotation data)
**Requirements**: UTIL-02
**Success Criteria**:
1. The utility ingests annotation data and outputs a per-keypoint sigma vector
2. Learned sigmas for the COCO-17 skeleton are within a sane range and differ per keypoint (e.g., wrists/ankles less certain than torso)
3. OKSort accepts the learned sigmas and the tracker runs unchanged

### Phase 7: Cross-Domain Evaluation & Analysis
**Goal**: Benchmark OKSort against competitors on both datasets, report box + keypoint HOTA, and produce per-sequence breakdowns with statistical significance — reproducible from saved CSVs.
**Depends on**: Phase 5, Phase 6
**Requirements**: BENCH-07, BENCH-09, BENCH-08
**Success Criteria**:
1. HOTA/MOTA/IDF1 (box) computed for OKSort and each competitor on PoseTrack21 and 3D-POP via TrackEval
2. Keypoint-HOTA computed via the PoseTrack21 eval fork for the pose-tracking results
3. Per-sequence metric tables produced with a statistical significance test comparing OKSort to each competitor
4. Results reproducible from saved CSVs (consistent with the v1.0 BENCH-04 convention)

## Progress

**Execution Order:** 4 → 5 → (6 can run alongside 5, both depend on 4) → 7

| Phase | Milestone | Plans Complete | Status | Completed |
|-------|-----------|----------------|--------|-----------|
| 1. Core Types & Math | v1.0 | 3/3 | Complete | 2026-03-24 |
| 2. Tracker Engine | v1.0 | 3/3 | Complete | 2026-03-24 |
| 3. Benchmark Harness | v1.0 | 3/3 | Complete | 2026-03-24 |
| 4. Dataset Integration | v2.0 | 3/3 | Complete | 2026-07-21 |
| 5. Detection Feed Generation | v2.0 | 0/TBD | Not started | - |
| 6. Sigma Estimation Utility | v2.0 | 0/TBD | Not started | - |
| 7. Cross-Domain Evaluation & Analysis | v2.0 | 0/TBD | Not started | - |
