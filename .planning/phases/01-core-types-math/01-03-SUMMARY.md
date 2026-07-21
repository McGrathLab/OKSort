---
phase: 01-core-types-math
plan: 03
subsystem: association-cost
tags: [oks, ocm, cost-matrix, gating, hungarian, numpy]
provides:
  - oks_cost_matrix (object keypoint similarity)
  - ocm_cost_matrix (observation-centric momentum / heading)
  - combined_cost_matrix (OKS + lambda*OCM)
  - gate_cost_matrix (distance/cost thresholding)
affects: [tracker-engine, two-phase-matching]
tech-stack:
  added: []
  patterns: [broadcasted-cost-matrices, empty-input-guards, cosine-similarity-heading]
key-files:
  created:
    - src/oksort/cost.py
    - tests/unit/test_cost.py
  modified:
    - src/oksort/__init__.py
key-decisions:
  - "OKS is confidence-weighted and normalized by the sum of detection confidence"
  - "OCM cosine similarity is clamped to [0,1]; anti-parallel headings are treated the same as perpendicular"
  - "Combined cost is (1-OKS) + lambda_ocm*(1-OCM); OCM skipped when heading_indices is None"
  - "All cost functions guard empty inputs (N=0 or M=0) by returning correctly-shaped arrays"
duration: unknown
completed: 2026-03-24
---

# Phase 1 Plan 03: Cost & Gating Functions Summary

**Implemented the four association primitives (OKS similarity, OCM heading similarity, combined cost, and gating) that form the core of OKSort's detection-to-track matching step.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 1 (TDD feature)
- **Files modified:** 3 (495 insertions)

## Accomplishments
- `oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas)` returns an (N,M) similarity matrix in [0,1]: 1.0 for identical keypoints, approaching 0 for distant ones, with values shifting as sigmas change (CORE-02, CORE-03). Verified for K=4, 6, 17.
- `ocm_cost_matrix(pred_kps, det_kps, heading_indices)` computes cosine similarity between heading vectors: 1.0 for parallel, 0.0 for perpendicular, 0.0 (clamped) for anti-parallel, and 0.0 for degenerate zero-length headings (CORE-04).
- `combined_cost_matrix(...)` composes `(1-OKS) + lambda_ocm*(1-OCM)`, reducing to `(1-OKS)` when `lambda_ocm=0` or `heading_indices is None` (CORE-05, default lambda_ocm=0.5).
- `gate_cost_matrix(cost, distances, distance_threshold, cost_threshold)` sets entries to `np.inf` where centroid distance or original cost exceeds thresholds (CORE-06).
- All four functions guard empty inputs and return correctly-shaped arrays.
- Reused `validate_sigmas` from types.py inside `oks_cost_matrix`.
- Exported all four functions from the `oksort` package.

## Task Commits
1. **OKS, OCM, combined cost, gating functions** - `05b4269`

## Files Created/Modified
- `src/oksort/cost.py` - oks_cost_matrix, ocm_cost_matrix, combined_cost_matrix, gate_cost_matrix with Google-style docstrings
- `tests/unit/test_cost.py` - unit tests for OKS, OCM, combined cost, gating, and empty-input edge cases
- `src/oksort/__init__.py` - exports for all four cost functions

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. OKS values are weighted by per-keypoint detection confidence and normalized by the confidence sum. Following the OCM convention, cosine similarity is clamped to [0,1] so anti-parallel headings are penalized the same as perpendicular ones, and degenerate (zero-length) heading vectors yield 0 similarity rather than a NaN. Empty-input guards run before any broadcasting to avoid shape errors. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
With the Detection type (01-01), Kalman filter (01-02), and these cost/gating functions (01-03) complete, Phase 1 delivers the full math foundation. The tracker engine in Phase 2 consumes `combined_cost_matrix` and `gate_cost_matrix` for two-phase Hungarian matching, and `oks_cost_matrix` for OCR history recovery.
