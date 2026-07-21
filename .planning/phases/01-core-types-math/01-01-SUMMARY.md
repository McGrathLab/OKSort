---
phase: 01-core-types-math
plan: 01
subsystem: core-types
tags: [dataclass, numpy, scipy, validation, keypoints]
provides:
  - Detection input dataclass with fail-fast shape validation
  - validate_sigmas utility with uniform-0.05 default
  - DEFAULT_SIGMA_VALUE constant
  - numpy/scipy declared as core dependencies
affects: [kalman, cost, tracker-engine]
tech-stack:
  added: [numpy>=1.24, scipy>=1.10]
  patterns: [frozen-dataclass, post-init-validation, arbitrary-K-skeletons]
key-files:
  created:
    - src/oksort/types.py
    - tests/unit/test_types.py
  modified:
    - pyproject.toml
    - src/oksort/__init__.py
key-decisions:
  - "Detection uses @dataclass(frozen=True, eq=False) so numpy array fields do not trigger ambiguous element-wise __eq__"
  - "Default per-keypoint sigma is 0.05 (uniform) when sigmas is None"
  - "Validation is fail-fast in __post_init__ so downstream code can trust input shapes"
duration: unknown
completed: 2026-03-24
---

# Phase 1 Plan 01: Core Types & Sigma Validation Summary

**Established the foundational Detection input type and sigma validation for arbitrary-K keypoint skeletons, with numpy/scipy declared as project dependencies.**

## Performance
- **Duration:** not recorded (reconstructed retroactively from git history)
- **Tasks:** 2
- **Files modified:** 4 (234 insertions)

## Accomplishments
- Added `numpy>=1.24` and `scipy>=1.10` to core project dependencies (CORE-01).
- Implemented the frozen `Detection` dataclass accepting `keypoints` (K,2), `keypoint_conf` (K,), and `scale`, validated for arbitrary K (tested K=4, 6, 17).
- Fail-fast `__post_init__` validation rejects mismatched array shapes, 1D keypoints, zero-length keypoints, conf/keypoint length mismatches, and non-positive scale with descriptive `ValueError`s.
- Implemented `validate_sigmas(sigmas, n_keypoints)`: returns `np.full(n_keypoints, 0.05)` when `None`, otherwise validates length and positivity (CORE-03).
- Defined `DEFAULT_SIGMA_VALUE = 0.05` constant.
- Exported `Detection`, `validate_sigmas`, `DEFAULT_SIGMA_VALUE` from the `oksort` package.

## Task Commits
1. **Detection dataclass, sigma validation, numpy/scipy deps** - `e6a3ebf`

## Files Created/Modified
- `src/oksort/types.py` - Detection dataclass, validate_sigmas, DEFAULT_SIGMA_VALUE constant
- `tests/unit/test_types.py` - unit tests for Detection shape validation and sigma validation across K=4/6/17
- `pyproject.toml` - added numpy and scipy to core dependencies
- `src/oksort/__init__.py` - public exports for the three new symbols

## Decisions & Deviations
Reconstructed retroactively from git history and PLAN.md; SUMMARY was not generated at execution time. The Detection dataclass was made `frozen=True, eq=False` to avoid the ambiguous truth-value problem that numpy arrays cause with the auto-generated `__eq__`. Validation was placed in `__post_init__` so all downstream consumers (Kalman filter, cost functions) can assume valid shapes. No deviations between PLAN.md and the committed files were found.

## Next Phase Readiness
The Detection type and sigma validation are in place and exported, unblocking the Kalman filter (Plan 01-02) and the cost functions (Plan 01-03), both of which depend on validated keypoint inputs and sigmas.
