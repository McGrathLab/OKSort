# Phase 2: Tracker Engine - Research

**Researched:** 2026-03-24
**Domain:** Multi-object keypoint tracking engine extraction
**Confidence:** HIGH

## Summary

Phase 2 extracts the tracker engine from AquaPose's `keypoint_tracker.py` (1516 lines) into a generalized, pip-installable library. Phase 1 already extracted the Kalman filter (`KeypointKalmanFilter`) and cost functions (`oks_cost_matrix`, `ocm_cost_matrix`, `combined_cost_matrix`, `gate_cost_matrix`). This phase extracts the remaining components: the per-track state machine (`_KFTrack`), the single-pass matching loop (`_SinglePassTracker`), and the public API wrapper (`KeypointTracker`), while generalizing away fish-specific hardcoding.

The source implementation is working and well-understood. The primary engineering challenge is re-wiring the tracker to use OKSort's Phase 1 Kalman filter (which uses a different state vector layout: interleaved `[x,y,vx,vy]` per keypoint vs. the source's block layout `[all positions, all velocities]`) and adapting to the generalized cost function signatures. The secondary challenge is removing domain-specific coupling (camera_id, bbox, Tracklet2D, fish-specific keypoint indices) while preserving algorithm correctness.

**Primary recommendation:** Port in layers: (1) TrackState enum + Track output dataclass, (2) internal _Track state machine using OKSort's KalmanFilter, (3) matching loop, (4) public KeypointTracker wrapper. Test each layer with synthetic data matching source behavior.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- Port algorithm logic from AquaPose preserving behavior
- Only diverge from source where domain-specific hardcoding limits generality
- Match source defaults for all tracker parameters (max_age=15, n_init=3, det_thresh=0.5, lambda_ocm=0.2, etc.)
- Reference keypoint configurable: replace hardcoded spine1 (index 2) with user-specified `reference_keypoint_index`
- Out-of-frame culling optional: opt-in by providing `frame_size` at init (None = disabled)
- Remove interpolation from tracker — keep tracker pure
- Drop camera_id — caller's concern
- `update()` accepts `list[Detection]`
- Add `det_confidence: float | None` to Detection dataclass (backward-compatible)
- Tracker handles confidence filtering internally (applies det_thresh, track_thresh, birth_thresh)
- `update()` returns `list[Track]` as frozen dataclass snapshots each frame
- Track exposes: track_id, keypoints, keypoint_conf, state, det_confidence, scale, velocities, age, hit_streak, detected_count
- All track states visible: tentative, confirmed, lost, merger (as enum)
- Returns ALL active tracks (not just confirmed) — caller filters by state
- Hungarian via `scipy.optimize.linear_sum_assignment`
- ORU: obs_history ring buffer with maxlen=5, restores pre-coast KF state on re-association
- OCR: scans obs_history in reverse, applies update if OKS > ocr_threshold
- Merger detection: reference keypoint distance-based, merged tracks get extended max_age (merger_max_age=90)
- Skip tracker-level get_state()/from_state() — defer to future phase
- pip-installable with numpy + scipy only, Python 3.11/3.12/3.13

### Claude's Discretion
- Internal class structure (_SinglePassTracker vs flat)
- Exact Track dataclass field ordering
- Test fixture design
- Module file organization (single file vs split)

### Deferred Ideas (OUT OF SCOPE)
- Tracker-level serialization (get_state/from_state) — future utility phase
- Post-tracking interpolation (gap fill, PCHIP) — future utility phase (UTIL-01)
- Sigma estimation utility — v2 requirement (UTIL-02)
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| TRK-01 | Two-phase matching: high-conf dets vs all tracks, low-conf vs recently-active unmatched | Source lines 747-867: exact two-phase matching algorithm documented with confidence split, Phase 2 eligibility (tsu == 0), birth from Phase 1 only |
| TRK-02 | Track lifecycle: tentative -> confirmed -> lost -> deleted | Source _KFTrack has tentative/confirmed; generalized version adds lost/merger as explicit enum states |
| TRK-03 | Per-track unique integer ID, monotonically incrementing | Source `_next_track_id` counter in _SinglePassTracker — direct port |
| TRK-04 | ORU: restore pre-coast KF state on re-association | Source `match_update()` lines 500-532: saves `_pre_coast_x`/`_pre_coast_P` on first miss, restores on re-match |
| TRK-05 | OCR: scan obs_history ring buffer for high-OKS past observation | Source `attempt_ocr()` lines 534-565: reverse scan, per-observation OKS, threshold check |
| TRK-06 | Merger detection: unmatched tracks near matched track enter merger state | Source lines 870-893: spine1 distance check, merger_partner_id, merger_frames counter, extended max_age |
| TRK-07 | Public API: update(detections) -> list[Track] | Generalized from source's frame-accumulation model to per-frame Track snapshot returns |
| TRK-08 | All parameters configurable at init | Source KeypointTracker.__init__ lists all params with defaults — direct mapping |
| PKG-01 | pip-installable with numpy+scipy only | Already configured in pyproject.toml: `dependencies = ["numpy>=1.24", "scipy>=1.10"]` |
| PKG-02 | Python 3.11, 3.12, 3.13 | Already configured: `requires-python = ">=3.11"` |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| numpy | >=1.24 | Array operations, linear algebra | Already a dependency |
| scipy | >=1.10 | `linear_sum_assignment` for Hungarian algorithm | Already a dependency |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| pytest | latest | Unit/integration testing | Already in dev deps |

### Alternatives Considered
None — stack is locked by user decision (numpy + scipy only).

## Architecture Patterns

### Recommended Module Structure
```
src/oksort/
├── __init__.py          # Public API exports (updated)
├── types.py             # Detection (updated with det_confidence), TrackState enum, Track dataclass
├── kalman.py            # KeypointKalmanFilter (existing, no changes)
├── cost.py              # Cost functions (existing, no changes)
└── tracker.py           # _Track (internal), KeypointTracker (public)
```

### Pattern 1: Two-File Split (track.py vs tracker.py)
**What:** Separate the Track output type + TrackState enum into `types.py` (alongside Detection) and keep the tracker engine in `tracker.py`.
**When to use:** When the output types are simple enough not to warrant their own module.
**Recommendation:** Put TrackState and Track in `types.py` since they are pure data types like Detection. This keeps module count low and follows the existing pattern.

### Pattern 2: Internal Track State Container
**What:** An internal `_Track` class wraps `KeypointKalmanFilter` + ORU/OCR state + lifecycle. Not exported.
**When to use:** Always — separates per-track mutable state from the public immutable `Track` snapshot.
**Key difference from source:** Source `_KFTrack` uses a separate `_KalmanFilter` class with block state layout. OKSort's `KeypointKalmanFilter` uses interleaved layout `[x,y,vx,vy,...]`. The `_Track` wrapper must adapt:
- `predicted_keypoints` property replaces `kf.x[:DIM_Z].reshape(K, 2)`
- `predicted_velocities` property replaces manual extraction
- `initiate()` method replaces direct state assignment
- Pre-coast state saving uses `get_state()`/`from_state()` instead of raw `x`/`P` copies

### Pattern 3: Per-Frame Track Snapshot
**What:** `update()` returns `list[Track]` frozen dataclass snapshots capturing each track's state at that frame.
**Why:** Source accumulates into `_KptTrackletBuilder` and returns `Tracklet2D` at the end. The generalized API returns per-frame snapshots so callers can process in real-time without waiting for video end.
**Impact on source logic:** After the predict/match/birth/death loop, iterate all active tracks and create Track snapshots.

### Anti-Patterns to Avoid
- **Leaking internal state:** _Track objects must never be returned directly; always create frozen Track snapshots
- **Hardcoded keypoint indices:** All references to `_SPINE1_IDX = 2` must go through `reference_keypoint_index` parameter
- **Mixing concerns:** Tracker should not do interpolation, bbox computation, or centroid logic — these are caller concerns

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Hungarian assignment | Custom greedy matching | `scipy.optimize.linear_sum_assignment` | Optimal assignment, handles edge cases, O(n^3) |
| Cost matrix computation | Inline cost math | Existing `combined_cost_matrix()` + `gate_cost_matrix()` from Phase 1 | Already tested, vectorized |
| Kalman filter | New KF implementation | Existing `KeypointKalmanFilter` from Phase 1 | Already tested with arbitrary K |

**Key insight:** Phase 1 already extracted all the math. This phase wires it together with the matching loop and state machine.

## Common Pitfalls

### Pitfall 1: Kalman State Vector Layout Mismatch
**What goes wrong:** Source `_KalmanFilter` uses block layout `[all_x, all_y, all_vx, all_vy]` (dim 4K but positions first). OKSort's `KeypointKalmanFilter` uses interleaved layout `[x1,y1,vx1,vy1,x2,y2,...]` (dim 4K per-keypoint blocks).
**Why it happens:** Different design decisions about state vector organization.
**How to avoid:** Use `predicted_keypoints` and `predicted_velocities` properties on `KeypointKalmanFilter` instead of direct state array indexing. Use `initiate()` instead of direct assignment. Use `get_state()`/`from_state()` for ORU pre-coast snapshots.
**Warning signs:** Tests show positions in wrong locations, velocities mixed with positions.

### Pitfall 2: OCR Scale Computation
**What goes wrong:** Source OCR computes scale from observation keypoint spread: `sqrt(sum(std(obs, axis=0)**2) * K + 1.0)`. This must be preserved exactly.
**Why it happens:** OCR calls `compute_oks_matrix` which needs a scale parameter, but the stored observation doesn't have a scale attached.
**How to avoid:** Either store scale alongside observations in the ring buffer, or recompute from keypoint spread as source does.
**Warning signs:** OCR never triggers, or triggers too aggressively.

### Pitfall 3: Two-Phase Matching Eligibility
**What goes wrong:** Phase 2 matching should only include tracks that were actively matched on the *previous* frame (time_since_update == 0 before this frame's matching), not all unmatched tracks.
**Why it happens:** Easy to check `time_since_update` after Phase 1 matching modifies it, instead of snapshotting before matching.
**How to avoid:** Snapshot `time_since_update` for all tracks BEFORE any matching occurs (as source does on line 815-817).
**Warning signs:** Low-confidence detections latch onto stale coasting tracks.

### Pitfall 4: Detection Confidence vs Keypoint Confidence
**What goes wrong:** Confusing `det_confidence` (overall detection score for splitting high/low) with `keypoint_conf` (per-keypoint scores used in OKS and Kalman R matrix).
**Why it happens:** Source uses `det.confidence` for splitting and `det.keypoint_conf` for cost matrix.
**How to avoid:** `det_confidence` on Detection is for threshold splitting. When `det_confidence` is None, fall back to mean of `keypoint_conf`. Clearly document both in Detection docstring.
**Warning signs:** All detections treated as high-confidence, or cost matrix ignores per-keypoint quality.

### Pitfall 5: Merger State Not Cleared on Re-Match
**What goes wrong:** Track in merger state must clear merger_partner_id and merger_frames when it gets re-matched.
**Why it happens:** Source does this in `match_update()` (line 528-529), easy to forget.
**How to avoid:** Clear merger state in the match_update equivalent when time_since_update resets.
**Warning signs:** Tracks permanently stuck in merger state.

## Code Examples

### Track Lifecycle in Source (adapt to OKSort)
```python
# Source _KFTrack.match_update() — ORU + state transition
def match_update(self, obs, confs):
    if self.time_since_update > 0 and self._pre_coast_x is not None:
        # ORU: reset to pre-coast state
        self.kf.x = self._pre_coast_x.copy()
        self.kf.P = self._pre_coast_P.copy()
        self._pre_coast_x = None
        self._pre_coast_P = None
    self.kf.update(obs=obs, confs=confs)
    self.obs_history.append((obs.copy(), confs.copy()))
    self.time_since_update = 0
    self.hit_streak += 1
    self.detected_count += 1
    self.merger_partner_id = None  # Clear merger state
    self.merger_frames = 0
    if self.state == "tentative" and self.hit_streak >= self.n_init:
        self.state = "confirmed"
```

### OKSort Adaptation Pattern (ORU with KeypointKalmanFilter)
```python
# OKSort adaptation using get_state()/from_state() for ORU
def match_update(self, keypoints, keypoint_conf):
    if self.time_since_update > 0 and self._pre_coast_state is not None:
        # ORU: restore pre-coast KF state
        self.kf = KeypointKalmanFilter.from_state(
            self._pre_coast_state, base_r=self._base_r
        )
        self._pre_coast_state = None
    self.kf.update(keypoints, keypoint_conf)
    self.obs_history.append((keypoints.copy(), keypoint_conf.copy()))
    # ... rest of state transitions
```

### Two-Phase Matching (Source Pattern to Preserve)
```python
# Snapshot BEFORE matching
pre_match_tsu = {tid: track.time_since_update for tid, track in active_tracks.items()}

# Phase 1: high-conf dets vs ALL tracks
p1_matches = run_hungarian(all_track_ids, high_conf_dets)

# Phase 2: low-conf dets vs RECENTLY ACTIVE unmatched tracks
p2_eligible = [tid for tid in unmatched_tids if pre_match_tsu[tid] == 0]
p2_matches = run_hungarian(p2_eligible, low_conf_dets)
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Source: block state `[pos\|vel]` | OKSort: interleaved `[x,y,vx,vy]` per kpt | Phase 1 design | Must use property accessors, not raw indexing |
| Source: strings for state ("tentative") | OKSort: TrackState enum | This phase | Type safety, exhaustive matching |
| Source: accumulate Tracklet2D | OKSort: per-frame Track snapshots | This phase | Real-time caller API |
| Source: `_KptTrackletBuilder` + bbox/centroid | OKSort: no bbox/centroid in tracker | This phase | Tracker is pose-only |

## Open Questions

1. **Detection.det_confidence backward compatibility**
   - What we know: Adding `det_confidence: float | None = None` to Detection is backward-compatible
   - What's unclear: Whether existing Phase 1 tests need updates for the new field
   - Recommendation: Add with default None, run existing tests to verify no breakage

2. **OCR OKS computation approach**
   - What we know: Source computes ad-hoc scale from keypoint spread for OCR's OKS check
   - What's unclear: Whether to use the Phase 1 `oks_cost_matrix` (expects batch arrays) or a simpler single-pair function
   - Recommendation: Use `oks_cost_matrix` with (1,K,2) arrays as source does — keeps implementation consistent

3. **Track "lost" vs "confirmed coasting"**
   - What we know: Source only has "tentative" and "confirmed" string states. CONTEXT.md adds "lost" and "merger".
   - What's unclear: Exact transition rules for "lost" — is it confirmed + time_since_update > 0?
   - Recommendation: `lost` = confirmed track that has `time_since_update > 0` (coasting). `merger` = track in merger state. These are computed from internal state when creating Track snapshots, not stored as the internal state string.

## Sources

### Primary (HIGH confidence)
- AquaPose source: `/home/tlancaster6/Projects/AquaPose/src/aquapose/core/tracking/keypoint_tracker.py` — complete 1516-line implementation, read in full
- OKSort Phase 1 code: `src/oksort/kalman.py`, `src/oksort/cost.py`, `src/oksort/types.py` — verified API signatures and state vector layout
- OKSort `pyproject.toml` — verified dependencies and Python version constraints

### Secondary (MEDIUM confidence)
- scipy `linear_sum_assignment` documentation — well-known stable API

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH - locked by user decision, already configured
- Architecture: HIGH - porting from working source with known behavior
- Pitfalls: HIGH - identified from direct source code analysis, not hypothetical

**Research date:** 2026-03-24
**Valid until:** 2026-06-24 (stable — porting from frozen source)
