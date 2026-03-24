# Phase 1: Core Types & Math - Research

**Researched:** 2026-03-24
**Domain:** Keypoint-based multi-object tracking cost functions and Kalman filtering
**Confidence:** HIGH

## Summary

Phase 1 implements the mathematical building blocks for OKSort: a Detection dataclass, OKS (Object Keypoint Similarity) cost matrix, OCM (Orientation Consistency Measure) cost matrix, combined cost function, gating, and a constant-velocity Kalman filter for arbitrary-K keypoint skeletons. All components are pure numpy/scipy math with no tracker loop dependency, making them independently unit-testable.

The domain is well-understood (OKS from COCO evaluation, Kalman filtering from classical control theory). The main implementation risks are: getting the OKS normalization correct (scale^2 in denominator, per-keypoint sigma weighting), handling edge cases in OCM (zero-length heading vectors), and building the Kalman filter state/covariance matrices for arbitrary K (4K-dimensional state).

**Primary recommendation:** Implement as three focused modules (`types.py`, `cost.py`, `kalman.py`) with pure-function math operating on numpy arrays, tested with synthetic data across K=4, K=6, and K=17.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- Frozen dataclass `Detection` with fields: `keypoints` (K,2), `keypoint_conf` (K,), `scale` (float)
- Multiple detections as `list[Detection]`; internal code stacks to arrays
- Heading keypoint indices at tracker config level, NOT on Detection
- Sigmas as `np.ndarray` shape (K,), uniform 0.05 default, fail-fast validation
- Scale required per detection, no auto-compute
- Cost functions accept raw numpy arrays (not Detection objects)
- `oks_cost_matrix(pred_kps, det_kps, det_conf, scales, sigmas) -> ndarray`
- `ocm_cost_matrix(pred_kps, det_kps, heading_indices) -> ndarray`
- `combined_cost_matrix(...)` = `(1 - OKS) + lambda_ocm * (1 - OCM)`
- Gating as separate composable function: `gate_cost_matrix(cost, distances, distance_threshold, cost_threshold) -> ndarray`
- Empty inputs return correctly-shaped empty arrays
- Class-based `KeypointKalmanFilter` with `predict()`, `update(keypoints, keypoint_conf)`, `get_state()`, `set_state()`/`from_state()`
- `get_state()` returns plain dict: `{'mean': ndarray, 'covariance': ndarray, 'n_keypoints': int}`
- Configurable `base_r`; `R_ii = base_r / conf_i`
- Convenience properties: `predicted_keypoints` (K,2) and `predicted_velocities` (K,2)
- All K=6 hardcoding removed; K-agnostic (4K-dimensional state)
- `heading_indices` optional; if not provided OCM skipped
- `centroid_index` configurable; defaults to mean of all keypoints
- No SkeletonConfig bundle; flat params on tracker init

### Claude's Discretion
- Module/file organization within `src/oksort/`
- Process noise Q parameterization for Kalman filter
- Exact scipy `linear_sum_assignment` integration (Phase 2, but cost matrix shape must be compatible)
- Test fixture design and synthetic data generation

### Deferred Ideas (OUT OF SCOPE)
- None for this phase
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| CORE-01 | Tracker accepts keypoints (K,2), keypoint_conf (K,), scale per detection for arbitrary K | Detection dataclass + validation; numpy array stacking |
| CORE-02 | OKS cost matrix from predicted/detected keypoints, weighted by confidence and normalized by scale | OKS formula: `exp(-d^2 / (2 * s^2 * sigma_k^2))`, vectorized over all track-detection pairs |
| CORE-03 | Per-keypoint sigmas default uniform 0.05, user override via array | Sigma validation (length, positive, non-zero); default factory |
| CORE-04 | OCM cost matrix from heading vectors at user-specified keypoint indices | Heading vector extraction, cosine similarity, edge case handling |
| CORE-05 | Combined cost = (1-OKS) + lambda_ocm*(1-OCM) with configurable weight | Simple arithmetic composition; lambda_ocm default |
| CORE-06 | Gating: pairs exceeding max distance or cost threshold set to infinity | `np.inf` masking; centroid distance computation |
| KF-01 | Constant-velocity Kalman filter with 4K-dimensional state for arbitrary K | State vector [x1,y1,vx1,vy1,...], F/H matrix construction for K keypoints |
| KF-02 | Measurement noise R scaled by inverse of per-keypoint confidence | Diagonal R with `R_ii = base_r / conf_i`; clamp low confidence |
| KF-03 | KF supports predict, update, state get/set for serialization | Dict-based state with mean, covariance, n_keypoints |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| numpy | >=1.24 | Array math for all cost/KF computations | Industry standard for numerical Python; already in ecosystem |
| scipy | >=1.10 | `linear_sum_assignment` for Hungarian algorithm (Phase 2), `linalg` for KF | Standard optimization/linalg library; no alternative needed |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| pytest | >=7.0 | Unit testing | Already configured in pyproject.toml |
| numpy.testing | (bundled) | `assert_allclose` for floating-point comparisons | All cost function and KF tests |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Hand-rolled KF | filterpy | filterpy last release 2018, incompatible with Python 3.11+ (already ruled out in STATE.md) |
| numpy KF | scipy.signal KalmanFilter | scipy's KF is for signal processing, not tracking; wrong abstraction level |

**Installation:**
```bash
# Add to pyproject.toml dependencies
dependencies = ["numpy>=1.24", "scipy>=1.10"]
```

## Architecture Patterns

### Recommended Module Structure
```
src/oksort/
├── __init__.py          # Public API exports
├── types.py             # Detection dataclass, type aliases
├── cost.py              # OKS, OCM, combined cost, gating functions
└── kalman.py            # KeypointKalmanFilter class
```

### Pattern 1: Pure Functions for Cost Math
**What:** Cost functions take numpy arrays, return numpy arrays. No object dependencies.
**When to use:** All cost matrix computations.
**Example:**
```python
def oks_cost_matrix(
    pred_kps: np.ndarray,  # (N, K, 2) - predicted keypoints for N tracks
    det_kps: np.ndarray,   # (M, K, 2) - detected keypoints for M detections
    det_conf: np.ndarray,  # (M, K) - per-keypoint confidence
    scales: np.ndarray,    # (M,) - object scales
    sigmas: np.ndarray,    # (K,) - per-keypoint sigma weights
) -> np.ndarray:           # (N, M) - OKS similarity matrix
```

### Pattern 2: Frozen Dataclass for Detection
**What:** Immutable detection container; validation in `__post_init__`.
**When to use:** Detection input type.
**Example:**
```python
@dataclass(frozen=True)
class Detection:
    keypoints: np.ndarray    # (K, 2)
    keypoint_conf: np.ndarray  # (K,)
    scale: float

    def __post_init__(self) -> None:
        # Validate shapes match
        if self.keypoints.ndim != 2 or self.keypoints.shape[1] != 2:
            raise ValueError(...)
        if self.keypoint_conf.shape[0] != self.keypoints.shape[0]:
            raise ValueError(...)
```

### Pattern 3: State-Dict Kalman Filter
**What:** KF class that externalizes state as plain dict for serialization.
**When to use:** KeypointKalmanFilter.
**Example:**
```python
class KeypointKalmanFilter:
    def __init__(self, n_keypoints: int, base_r: float = 1.0):
        self._n_keypoints = n_keypoints
        dim = 4 * n_keypoints
        self._mean = np.zeros(dim)
        self._covariance = np.eye(dim) * 10.0

    def get_state(self) -> dict[str, Any]:
        return {
            'mean': self._mean.copy(),
            'covariance': self._covariance.copy(),
            'n_keypoints': self._n_keypoints,
        }
```

### Anti-Patterns to Avoid
- **Mutable Detection objects:** Frozen dataclass prevents accidental mutation during tracking
- **Object-oriented cost functions:** Cost functions should be stateless pure functions, not methods on a tracker class
- **Hardcoded K:** Every array dimension must derive from `n_keypoints` parameter, never from a constant

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Hungarian assignment | Custom assignment solver | `scipy.optimize.linear_sum_assignment` | NP-hard problem with optimized C implementation; edge cases in ties/infinities |
| Matrix inversion in KF | Manual inverse | `np.linalg.solve` or `np.linalg.inv` | Numerical stability, handles singular/near-singular cases |
| Floating-point comparison in tests | `==` comparison | `numpy.testing.assert_allclose` | Floating-point arithmetic makes exact equality unreliable |

**Key insight:** The math is standard (OKS from COCO, KF from control theory). The value is in correct vectorized implementation, not novel algorithms.

## Common Pitfalls

### Pitfall 1: OKS Scale Normalization
**What goes wrong:** OKS formula divides by `2 * scale^2 * sigma_k^2`. Getting the normalization wrong produces similarity values that don't range [0, 1].
**Why it happens:** Multiple OKS formulations exist in literature; COCO uses `scale = sqrt(area)` of bounding box.
**How to avoid:** Use the standard formula: `oks_k = exp(-d_k^2 / (2 * s^2 * sigma_k^2))` where `d_k` is Euclidean distance for keypoint k, `s` is object scale, `sigma_k` is the per-keypoint sigma. Final OKS = mean over visible keypoints weighted by confidence.
**Warning signs:** OKS values outside [0, 1], or OKS insensitive to sigma changes.

### Pitfall 2: Zero-Length Heading Vectors
**What goes wrong:** When two heading keypoints coincide (same position), the heading vector has zero length. Normalizing produces NaN/inf.
**Why it happens:** Low-confidence detections or occluded keypoints can produce degenerate poses.
**How to avoid:** Check heading vector norm before normalization. If below epsilon, return OCM=0 (no orientation information) or skip that pair.
**Warning signs:** NaN values in cost matrix, runtime warnings about division by zero.

### Pitfall 3: Kalman Filter Covariance Becoming Non-Positive-Definite
**What goes wrong:** After many predict-without-update cycles (coasting), numerical drift can make covariance matrix lose positive-definiteness.
**Why it happens:** Floating-point accumulation in matrix multiplication.
**How to avoid:** Symmetrize covariance after each update: `P = (P + P.T) / 2`. Optionally add small diagonal regularization.
**Warning signs:** Negative eigenvalues in covariance, `np.linalg.cholesky` failing.

### Pitfall 4: Empty Input Arrays
**What goes wrong:** Functions crash on zero tracks or zero detections.
**Why it happens:** Between-frame gaps, initialization, edge frames.
**How to avoid:** Check for empty inputs first, return correctly-shaped empty arrays (e.g., `np.empty((0, M))` or `np.empty((N, 0))`).
**Warning signs:** IndexError, shape mismatch errors in downstream code.

### Pitfall 5: Frozen Dataclass with Numpy Arrays
**What goes wrong:** `@dataclass(frozen=True)` with numpy array fields — `__eq__` and `__hash__` don't work as expected since numpy arrays use element-wise comparison.
**Why it happens:** numpy overrides `__eq__` to return arrays, not booleans.
**How to avoid:** Override `__eq__` and `__hash__` if needed, or simply don't rely on Detection equality/hashing. For this project, Detections are consumed as lists, not used in sets/dicts, so this is acceptable. Use `eq=False` on the dataclass if needed.
**Warning signs:** `ValueError: The truth value of an array is ambiguous` when comparing Detections.

## Code Examples

### OKS Cost Matrix (Vectorized)
```python
def oks_cost_matrix(
    pred_kps: np.ndarray,   # (N, K, 2)
    det_kps: np.ndarray,    # (M, K, 2)
    det_conf: np.ndarray,   # (M, K)
    scales: np.ndarray,     # (M,)
    sigmas: np.ndarray,     # (K,)
) -> np.ndarray:            # (N, M) OKS similarity
    # Squared distances: (N, M, K)
    diff = pred_kps[:, np.newaxis, :, :] - det_kps[np.newaxis, :, :, :]
    d_sq = np.sum(diff ** 2, axis=-1)  # (N, M, K)

    # Denominator: 2 * scale^2 * sigma^2, broadcast (M, K)
    denom = 2.0 * (scales[:, np.newaxis] ** 2) * (sigmas[np.newaxis, :] ** 2)  # (M, K)

    # Per-keypoint OKS: (N, M, K)
    oks_per_kp = np.exp(-d_sq / denom[np.newaxis, :, :])

    # Weighted mean over keypoints using detection confidence
    # (N, M, K) * (M, K) -> weighted sum -> (N, M)
    weighted = oks_per_kp * det_conf[np.newaxis, :, :]
    oks = np.sum(weighted, axis=-1) / np.maximum(np.sum(det_conf, axis=-1)[np.newaxis, :], 1e-8)

    return oks
```

### Kalman Filter State Construction
```python
def _build_transition_matrix(n_keypoints: int, dt: float = 1.0) -> np.ndarray:
    """Build state transition matrix F for constant-velocity model.

    State vector layout: [x1, y1, vx1, vy1, x2, y2, vx2, vy2, ...]
    Each keypoint block: [x, y, vx, vy] with x' = x + vx*dt, y' = y + vy*dt.
    """
    dim = 4 * n_keypoints
    F = np.eye(dim)
    for i in range(n_keypoints):
        base = 4 * i
        F[base, base + 2] = dt      # x += vx * dt
        F[base + 1, base + 3] = dt  # y += vy * dt
    return F

def _build_measurement_matrix(n_keypoints: int) -> np.ndarray:
    """Build measurement matrix H that extracts positions from state.

    Measurement: [x1, y1, x2, y2, ...] (2K-dimensional)
    State: [x1, y1, vx1, vy1, x2, y2, vx2, vy2, ...] (4K-dimensional)
    """
    dim_state = 4 * n_keypoints
    dim_meas = 2 * n_keypoints
    H = np.zeros((dim_meas, dim_state))
    for i in range(n_keypoints):
        H[2 * i, 4 * i] = 1.0       # x
        H[2 * i + 1, 4 * i + 1] = 1.0  # y
    return H
```

## Open Questions

1. **Process noise Q parameterization**
   - What we know: Q controls prediction uncertainty growth. Standard approach is diagonal Q with position/velocity noise terms.
   - What's unclear: Optimal Q values depend on the motion model and application domain. For animal tracking, higher velocity noise may be appropriate.
   - Recommendation: Use a simple diagonal Q with configurable `process_noise_position` and `process_noise_velocity` parameters. Defaults can be tuned later. A common pattern is `q_pos = 1.0, q_vel = 0.01`.

2. **Confidence clamping for R matrix**
   - What we know: `R_ii = base_r / conf_i`. If `conf_i` is very small or zero, R becomes huge or infinite.
   - What's unclear: Exact minimum confidence threshold.
   - Recommendation: Clamp confidence to `max(conf_i, 1e-4)` to prevent infinite measurement noise. Document the clamp.

## Sources

### Primary (HIGH confidence)
- COCO Evaluation API — OKS formula definition and sigma conventions
- NumPy documentation — broadcasting, vectorized operations
- Kalman filter standard formulation — state-space models, predict/update equations

### Secondary (MEDIUM confidence)
- OC-SORT paper (Cao et al., 2023) — OCM (Observation-Centric Momentum) formulation
- ByteTrack paper (Zhang et al., 2022) — two-phase matching pattern (used in Phase 2)

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — numpy/scipy are the only reasonable choices for numerical Python
- Architecture: HIGH — pure functions + dataclass + KF class is standard pattern
- Pitfalls: HIGH — well-known numerical computing issues (NaN, empty arrays, covariance drift)

**Research date:** 2026-03-24
**Valid until:** 2026-04-24 (stable domain, no rapidly changing APIs)
