# OKSort

## What This Is

OKSort is a pip-installable Python library for keypoint-based multi-object tracking. Instead of associating detections by bounding-box IoU, it uses Object Keypoint Similarity (OKS) plus an Orientation-Corrected Motion (OCM) heading term, so it tracks full pose geometry and works with arbitrary keypoint skeletons (any K). It is aimed at researchers and practitioners tracking articulated or oriented targets (fish, animals, people) from pose-estimator output, and ships with a benchmark harness that compares it against standard box-based trackers.

## Core Value

Accurate multi-object tracking via full pose geometry — the tracker must work with arbitrary keypoint skeletons and outperform bbox-based trackers on noisy keypoint data.

## Requirements

### Validated

<!-- Shipped and confirmed in v1.0. -->

- ✓ Keypoint-first association: OKS cost + OCM heading term instead of IoU — v1.0
- ✓ Arbitrary-K skeleton support (validated for K=4, 6, 17) — v1.0
- ✓ Constant-velocity Kalman filter with 4K state, confidence-scaled measurement noise — v1.0
- ✓ Two-phase (high/low confidence) matching with Hungarian assignment and gating — v1.0
- ✓ Track lifecycle (tentative→confirmed→lost→deleted) with ORU/OCR occlusion recovery — v1.0
- ✓ Merger detection with extended max_age — v1.0
- ✓ numpy + scipy-only core; Python 3.11–3.13 — v1.0
- ✓ Benchmark harness: AquaPose HDF5 loader, boxmot competitors, HOTA/MOTA/IDF1 via TrackEval, CSV + figures, sigma sensitivity — v1.0
- ✓ KeySORT baseline tracker for comparison (quick task) — v1.0
- ✓ Beta release prep: README, pyproject metadata (quick task) — v1.0

### Active

<!-- Next milestone (v2.0): extended, publication-grade benchmarking. -->

- [ ] Benchmark on datasets beyond fish — primary target PoseTrack21 (human, K=17), plus a candidate animal set (e.g. 3D-POP K=9 or APT-36K K=17)
- [ ] Loader + MOTChallenge adapters for the new dataset(s), parallel to the AquaPose HDF5 loader
- [ ] Detection-feed strategy for datasets that ship GT keypoints only (run an off-the-shelf pose estimator, e.g. YOLO11-pose / RTMPose, or a controlled GT-perturbation ablation)
- [ ] Pose-aware evaluation: keypoint-HOTA (PoseTrack21 eval kit) alongside the existing box-based TrackEval path
- [ ] Publication-ready cross-domain results table demonstrating generality across skeletons/domains

### Out of Scope

- ReID / appearance features — violates numpy+scipy core constraint; orthogonal to the geometric-purity value proposition
- Training / learning components — tracker is inference-only; no torch/tensorflow in core
- 3D tracking / multi-camera association — different problem requiring calibration
- Real-time video streaming — adds heavy I/O deps; tracker operates on detection arrays
- Auto-detection integration (YOLO in core) — callers bring their own detector; keeps modular insertion
- GUI / annotation tooling — not a tracker library responsibility

## Context

- v1.0 shipped as a beta release (~6,400 LOC across src/benchmarks/baselines/tests, 24 commits, 2026-03-24 → 2026-04-20).
- Core is numpy + scipy only; benchmark extras (boxmot, h5py, matplotlib, TrackEval) are optional dependencies.
- Original validation domain is fish (AquaPose, K=6), where OKSort leads all box-based competitors on HOTA/MOTA/IDF1 (see README table). AquaPose is notable as the one dataset with real detector-produced per-keypoint confidences.
- v2.0 goal is publication: the main gap is benchmarking on additional public datasets that have BOTH cross-frame identity GT AND per-object keypoints. Dataset landscape researched 2026-07-21; PoseTrack21 verified as the primary human candidate (MIT license, ships MOT-format GT + keypoints + a keypoint-HOTA evaluator).
- Known integration notes for v2: non-AquaPose datasets ship GT keypoints (no detector confidence) → synthesize a detection feed; stock TrackEval is box-only → keypoint-HOTA needs the PoseTrack21 eval fork; PoseTrack21 download is gated behind a signed agreement.
- boxmot ^16.0 lacks Python 3.13 support — benchmark-layer limitation to document.

## Constraints

- **Tech stack**: Core = numpy + scipy only — the geometric-purity value proposition and pip-install footprint depend on it.
- **Compatibility**: Python 3.11, 3.12, 3.13 for the core package.
- **Dependencies**: All benchmark/eval tooling stays in optional extras, never core runtime.
- **Dependencies**: filterpy ruled out (last release 2018, incompatible with Python 3.11+); Kalman filter is hand-rolled.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| OKS + OCM cost instead of IoU | Full pose geometry enables stronger association than boxes | ✓ Good — leads competitors on AquaPose |
| numpy + scipy-only core; heavy deps in benchmark extras | Keeps install light, preserves geometric-purity claim | ✓ Good |
| Hand-rolled Kalman (filterpy rejected) | filterpy unmaintained since 2018, breaks on py3.11+ | ✓ Good |
| Roadmap split into Core Types / Tracker Engine / Benchmark Harness | Enforce dependency order; math testable before tracker | ✓ Good |
| PoseTrack21 as primary v2 benchmark dataset | Only candidate with MOT-format IDs + keypoints + keypoint-HOTA, MIT license | — Pending (v2.0) |
| boxmot ^16.0 as competitor source | Standard box-tracker implementations | ⚠️ Revisit — lacks Python 3.13 support |

## Current State

**Shipped:** v1.0 (beta) — full keypoint tracker + benchmark harness, validated on AquaPose fish (K=6), leading all box-based competitors on HOTA/MOTA/IDF1.

## Current Milestone: v2.0 Extended Benchmarking

**Goal:** Publication-grade cross-domain benchmarking of the v1.0 tracker across three skeletons/domains (fish K=6, human K=17, pigeon K=9).

**Target features:**
- PoseTrack21 (human, K=17) and 3D-POP (pigeon, K=9) loaders + arbitrary-K MOTChallenge adapters (DATA-04…06)
- Real pose-estimator detection feeds with confidence — YOLO11-pose/RTMPose for PoseTrack21, 3D-MuPPET pretrained for 3D-POP (FEED-01…03)
- Box + keypoint HOTA evaluation with per-sequence statistical significance (BENCH-07, BENCH-09, BENCH-08)
- Sigma-estimation utility to learn per-keypoint OKS sigmas from annotations (UTIL-02)

**Phases:** 4 Dataset Integration → 5 Detection Feeds → 6 Sigma Estimation → 7 Cross-Domain Evaluation & Analysis.

**Status:** PoseTrack21 annotations obtained (2026-07-21). **Machine-swap planned for Phase 5:** the large image/video downloads (PoseTrack18 images ≈114 GB; 3D-POP 4K corpus 100s of GB) don't fit the current dev machine (~20 GB free), so Phase 5 runs on a bigger-drive PC. Phase 4 (annotations only) completes here. `.planning/` is committed to git to enable a clean clone-and-continue on the new machine.

---
*Last updated: 2026-07-21 — v2.0 milestone kicked off (requirements + roadmap defined).*
