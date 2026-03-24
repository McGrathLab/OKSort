# Phase 3: Benchmark Harness - Research

**Researched:** 2026-03-24
**Status:** Complete

## HDF5 Data Structure

### File: `./data/gt_2d_tracking.h5`

The file contains 13 camera groups, each named by camera ID (e.g., `e3v829d`, `e3v82e0`, `e3v831e`). Each group has 7 parallel arrays (same length per camera, rows are individual detections):

| Dataset | Shape | Dtype | Notes |
|---------|-------|-------|-------|
| `frame` | (N,) | int32 | Frame number (NOT contiguous; sparse) |
| `gt_fish_id` | (N,) | int32 | Ground-truth ID; **-1 = false positive** |
| `keypoints` | (N, 6, 2) | float32 | 6-keypoint fish pose (x, y) |
| `keypoint_conf` | (N, 6) | float32 | Per-keypoint confidence |
| `det_confidence` | (N,) | float32 | Overall detection confidence |
| `obb_points` | (N, 4, 2) | float32 | Oriented bounding box corners |
| `obb_angle` | (N,) | float32 | OBB rotation angle |

### Camera sizes (total detection rows):
- Small: e3v82f9 (402), e3v832e (1,385), e3v83ef (1,875)
- Medium: e3v829d (5,377), e3v83ee (5,979), e3v82e0 (21,207), e3v83e9 (21,933)
- Large: e3v83f1 (43,990), e3v8334 (45,319), e3v831e (59,763), e3v83eb (62,524), e3v83f0 (72,381)

### Key observations:
- Frame numbers are sparse (not every frame has detections) and don't start at 0
- `gt_fish_id = -1` marks false positive detections (no ground-truth match)
- K=6 keypoints for all cameras (AquaPose fish skeleton)
- Unique GT IDs per camera range from ~3 to ~10 fish

## OBB to BBox Conversion

OBB corners are 4 points in (x,y). Axis-aligned bounding box: `min(x), min(y), max(x)-min(x), max(y)-min(y)` for (x, y, w, h) format. This is needed for:
1. boxmot tracker inputs (ByteTrack, OC-SORT, StrongSORT expect bbox format)
2. MOTChallenge format ground-truth files

## boxmot API (v16.x)

boxmot trackers accept detections in `(x1, y1, x2, y2, confidence, class_id)` format (xyxy, not xywh). The update call signature:

```python
from boxmot import BYTETracker, OCSORT, StrongSORT

tracker = BYTETracker()
# dets: np.ndarray of shape (N, 6) — [x1, y1, x2, y2, conf, cls]
# img: np.ndarray (frame image) — required for StrongSORT (ReID), can be dummy for BYTETrack/OC-SORT
tracks = tracker.update(dets, img)
# Returns: np.ndarray of shape (M, 8) — [x1, y1, x2, y2, track_id, conf, cls, idx]
```

**Key considerations:**
- StrongSORT requires a frame image for ReID features — since we have keypoint data only (no images), we need to provide a blank/dummy image or skip StrongSORT if it fails without real images
- BYTETracker and OCSORT work purely on bounding boxes, no image needed
- Class ID can be 0 for all detections (single class: fish)
- boxmot requires torch as a dependency

## TrackEval API

TrackEval can be used programmatically (not just CLI):

```python
import trackeval

eval_config = trackeval.Evaluator.get_default_eval_config()
dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
metrics_config = {'METRICS': ['HOTA', 'CLEAR', 'Identity']}

evaluator = trackeval.Evaluator(eval_config)
dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
metrics_list = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]

output = evaluator.evaluate(dataset_list, metrics_list)
```

### MOTChallenge Directory Structure

TrackEval expects this directory layout:
```
benchmark_root/
  gt/
    mot_challenge/
      SEQNAME-split/
        seqinfo.ini
        gt/
          gt.txt           # frame,id,x,y,w,h,conf,class,visibility
  trackers/
    mot_challenge/
      SEQNAME-split/
        TRACKER_NAME/
          data/
            SEQNAME.txt    # frame,id,x,y,w,h,conf,-1,-1,-1
```

### MOTChallenge Format (gt.txt)
Each line: `frame_id, track_id, x, y, w, h, confidence, class, visibility`
- frame_id: 1-indexed
- For GT: confidence=1, class=1 (pedestrian, but we use for fish), visibility=1.0
- For tracker output: same but last 3 fields are -1,-1,-1

### seqinfo.ini
```ini
[Sequence]
name=SEQNAME
imDir=img1
frameRate=30
seqLength=NFRAMES
imWidth=WIDTH
imHeight=HEIGHT
imExt=.jpg
```

## Integration Architecture

### Loader → Detection conversion
1. Load HDF5 per-camera group
2. Group rows by frame number
3. For each frame, yield list of dicts with all fields
4. Filter out `gt_fish_id == -1` for GT (keep for detections fed to trackers)

### OKSort adapter
- Convert each frame's detections to `Detection(keypoints, keypoint_conf, scale, det_confidence)`
- Scale from OBB: sqrt of OBB area (shoelace formula on 4 corners)
- Feed to `KeypointTracker.update()`

### boxmot adapter
- Convert OBB corners to xyxy bbox: `(min_x, min_y, max_x, max_y)`
- Stack as `(N, 6)` array with `[x1, y1, x2, y2, det_confidence, 0]`
- Feed to `tracker.update(dets, img)`

### MOTChallenge adapter
- Write GT file from HDF5 gt_fish_id (excluding -1)
- Write tracker output files from each tracker's per-frame results
- Generate seqinfo.ini from frame range

## Sigma Sensitivity Design

Leave-one-out: for each of K=6 keypoints, set that keypoint's sigma to a large value (e.g., 1.0 — effectively ignoring it) while keeping others at their baseline.

Configurations to test:
1. **Uniform baseline**: all sigmas = 0.05 (default)
2. **AquaPose-tuned**: [0.08, 0.06, 0.04, 0.04, 0.05, 0.07]
3. **Leave-out-0** through **Leave-out-5**: one keypoint sigma set to 1.0, others at AquaPose-tuned values

Primary metric: HOTA. Output: bar chart + CSV.

## File Organization

```
benchmarks/
  __init__.py
  loader.py          # HDF5 loading, per-frame iterator
  adapters.py        # OBB→bbox, MOTChallenge format writers
  runners.py         # Tracker execution (OKSort + boxmot competitors)
  evaluate.py        # TrackEval wrapper, metric collection
  figures.py         # matplotlib figure generation + CSV export
  sensitivity.py     # Sigma sensitivity analysis
  results/           # Output directory (gitignored)
```

## Dependency Strategy

pyproject.toml optional extras:
```toml
[project.optional-dependencies]
benchmark = ["boxmot>=16.0", "h5py>=3.0", "matplotlib>=3.7", "trackeval"]
```

Core `oksort` package remains numpy + scipy only (BENCH-05). Note: torch is pulled in transitively by boxmot/StrongSORT.

## Risks and Mitigations

1. **StrongSORT needs images**: If ReID features fail without real images, fall back to dummy images or document StrongSORT results as degraded
2. **TrackEval installation**: trackeval may need to be installed from GitHub (not always on PyPI in recent versions) — document in extras
3. **Large datasets**: e3v83f0 has 72K rows — ensure loader is memory-efficient (generator pattern)
4. **Frame numbering**: HDF5 frames are sparse — MOTChallenge expects contiguous 1-indexed frames. Need a frame renumbering map

## RESEARCH COMPLETE
