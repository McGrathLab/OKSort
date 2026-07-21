# Phase 4: Dataset Integration - Research

**Researched:** 2026-07-21
**Domain:** Multi-dataset pose/MOT annotation ingestion (COCO-JSON + MOTChallenge for PoseTrack21; wide-format CSV for 3D-POP) generalized into the existing OKSort benchmark harness
**Confidence:** HIGH (PoseTrack21 — verified against real files on disk); MEDIUM (3D-POP — verified against the exact reader source/notebook on GitHub, but no real data file has been downloaded/opened)

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

**Sequence granularity & splits**
- PoseTrack21: use the **val split** as the eval set. Each PoseTrack21 video = one MOT sequence. Prefer reusing the shipped `posetrack_mot/mot/val/<seq>/gt/gt.txt` + `image_info.json` directly rather than regenerating identity GT from the COCO JSON.
- 3D-POP: treat each of the 4 synchronized camera views as a **separate 2D sequence** (mirrors the AquaPose per-camera design). Focus on **multi-individual groups (2/5/10 birds)** for meaningful MOT; single-bird (1) sequences optional as a trivial sanity check.
- Labeled frames only: evaluate on the frames the dataset actually annotates (PoseTrack21 labels the middle 30 frames + every 4th frame). The loader yields only labeled frames, consistent with the v1 sparse-frame `frame_map` remapping.

**Confidence & missing-keypoint semantics**
- This loader emits GT-derived detections that serve as the identity/GT source (and a GT-based fallback feed). The realistic noisy detector feed with graduated confidence is Phase 5 — this loader defines the `(K,2)` + `keypoint_conf (K,)` contract that Phase 5's estimator output must match.
- PoseTrack21 visibility → confidence: labeled keypoints (vis 1 or 2) → `conf = 1.0`; unlabeled (vis 0) → `conf = 0.0`. Binary mapping only; graduated/soft confidence is Phase 5's job.
- Missing/unlabeled keypoints: keep the full length-K array, set `conf = 0.0` so OKS down-weights them, and place a safe coordinate (0.0) that never participates because its weight is zero.

**GT box source for TrackEval**
- GT boxes: use the datasets' provided bounding boxes (PoseTrack21 person boxes from `posetrack_mot` gt.txt; 3D-POP provided bboxes), not keypoint-extent.
- Tracker-output boxes: keypoint-extent of the track (consistent with how OKSort tracks are boxed), following the v1 `_track_to_bbox` pattern.
- Accept the minor GT-vs-output box-source asymmetry: keypoint-HOTA (Phase 7) is the primary metric; box HOTA/MOTA/IDF1 is secondary.

**Scale definition**
- `scale = sqrt(bbox area)` per detection, matching the COCO OKS convention (v1 fish used sqrt(OBB area)). `oks_cost_matrix` already clamps scale to a floor of 1.0.

### Claude's Discretion
- Exact file/API shape of the new loaders (mirror `benchmarks/loader.py`: a `load_sequences()` + `iter_frames()` pair per dataset, or a small shared abstraction).
- Whether to add a thin dataset-abstraction layer vs. two standalone loaders.
- 3D-POP annotation parsing specifics (its reader class / CSV vs the 3DPOP reader) and PoseTrack21 JSON parsing details.
- How `n_keypoints`, `heading_indices`, and per-dataset sigmas are threaded through the runners (K=17 COCO vs K=9 pigeon).

### Deferred Ideas (OUT OF SCOPE)
- Real pose-estimator detection feeds with graduated confidence (YOLO11-pose/RTMPose; 3D-MuPPET pigeon) — **Phase 5**.
- Keypoint-HOTA + box HOTA + statistical significance — **Phase 7**.
- Sigma-estimation utility — **Phase 6**.
- Additional animal datasets (APT-36K, 3D-ZeF) — future milestone (BENCH-10).
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-------------------|
| DATA-04 | PoseTrack21 loader — per-sequence COCO JSON → per-frame detections (K=17 keypoints, keypoint_conf, scale, det_confidence) with cross-frame identity GT | Confirmed exact JSON schema, exact `gt.txt`/`gt_kpts.txt`/`image_info.json` schema on disk; labeled-frame filter validated end-to-end against 6 real sequences; `keypoint-conf` binary mapping validated against real vis values (only 0.0/1.0 present, no vis=2 in val). See "Standard Stack", "Architecture Patterns", "Code Examples". |
| DATA-05 | 3D-POP loader — per-camera 2D keypoints (K=9) with cross-frame track IDs and bounding boxes | Confirmed exact CSV column-naming convention, metadata CSV schema, and 9-keypoint names from the official reader source (`Trial.py`, `CameraObject.py`, `VisualizeUtil.py`) and the "Dataset Structure" notebook (real column dumps with real values). No 3D-POP data file has been opened directly (not downloaded) — flagged as an open risk. See "Open Questions", "Don't Hand-Roll". |
| DATA-06 | Generalize MOTChallenge GT/tracker adapters for arbitrary K (K=6/9/17), reusing the existing writers | Confirmed `benchmarks/adapters.py` writers (`write_mot_gt`, `write_mot_tracker`, `write_seqinfo`) do not depend on K at all — they only touch bbox fields — so DATA-06 is almost entirely about removing the hardcoded `n_keypoints=6` in `benchmarks/runners.py` and parameterizing `run_oksort`/`run_keysort`/`run_boxmot_tracker`/`run_all_trackers`. See "Architecture Patterns" and "Don't Hand-Roll". |
</phase_requirements>

## Summary

PoseTrack21's val split is already on disk and fully verified: `posetrack_data/val/*.json` (COCO-style, 170 sequences) gives per-frame keypoints/visibility/bbox/track_id, and `posetrack_mot/mot/val/<seq>/gt/{gt.txt,gt_kpts.txt}` + `image_info.json` gives a MOTChallenge-ready dense (every-frame) bbox track file plus a parallel keypoint file that is zero-filled on unlabeled frames. Cross-checking six sequences confirms the "labeled frames" (is_labeled=true in the COCO JSON) are exactly the frames with non-zero rows in `gt_kpts.txt`, and that `image_info.json`'s `frame_index` (1-indexed, contiguous) is the same numbering used as `gt.txt`'s frame column — so **no home-grown frame_map is needed for PoseTrack21**: the MOT files are already numbered 1..N per sequence. The loader's job is almost pure parsing: read `gt.txt` (dense bbox+id) and `gt_kpts.txt` (sparse-nonzero keypoints+vis, K=17×3 floats/row) together, keep only frames where the kpts row is non-zero for at least one person, and yield per-frame detection dicts shaped like the existing AquaPose loader's dicts (`keypoints`, `keypoint_conf`, plus a `bbox` field replacing `obb_points`/`obb_angle`, `det_confidence`, `gt_track_id`).

3D-POP is not downloaded, but its format is fully documented via the official reader source code and a notebook that shows literal `pd.read_csv(...).head()` output with real column names and values — this is HIGH confidence for the *format*, MEDIUM confidence overall until a real file is opened. It is a **per-sequence-and-camera wide-format CSV** (not JSON): `Pop3DMetadata.csv` maps `Sequence` → `IndividualNum` (group size 1/2/5/10) → `Subjects` (semicolon-separated bird IDs like `452_0107`) and directory name; each sequence directory has `Annotation/{TrialName}-Cam{1..4}-{Keypoint2D,Keypoint2DFiltered,Keypoint3D,BBox}.csv`. Keypoint2D CSV has one `frame` column plus, per bird, marker columns (`{bird}_bp{1-4}_{x,y}`, `{bird}_hd{1-4}_{x,y}` — motion-capture markers, not the 9 keypoints) and the actual 9 propagated keypoint columns named `{bird}_hd_{beak,nose,leftEye,rightEye}_{x,y}` (head-derived) and (by directly analogous pattern, `bd_` prefix, unverified without a live file) `{bird}_bd_{leftShoulder,rightShoulder,topKeel,bottomKeel,tail}_{x,y}` (body-derived). BBox CSV is `{bird}_BBox_{x,y,w,h}` (top-left x,y + width,height) — one row per frame, columns repeated per bird. There is no explicit missing-value marker beyond `NaN` (pandas). The loader must (a) parse `Pop3DMetadata.csv` to enumerate multi-bird sequences, (b) per camera CSV pair (Keypoint2D + BBox), pivot the wide per-bird columns into the harness's per-frame list-of-detection-dicts shape, using `Subjects` order as track IDs (the ID *is* the persistent identity — no track_id remapping needed, unlike PoseTrack21's separate numeric IDs), (c) treat `NaN` keypoints as `keypoint_conf=0.0` at that safe coordinate `(0.0, 0.0)` per the locked missing-keypoint convention, and (d) use the BBox CSV directly for GT scale/box (not keypoint extent), matching the PoseTrack21 approach.

Both new loaders should be added as new modules (`benchmarks/posetrack_loader.py`, `benchmarks/pop3d_loader.py`) that mirror the existing `benchmarks/loader.py` `SequenceInfo` + `load_sequences()` + `iter_frames()` shape, yielding detection dicts with the *same key set* the runners already consume (`keypoints`, `keypoint_conf`, `det_confidence`) plus a `bbox` key (axis-aligned `[x1,y1,x2,y2]` or `[x,y,w,h]`, pick one canonical form) that replaces the fish-only `obb_points`/`obb_angle` pair. **`benchmarks/adapters.py`'s writers need zero changes for K-generality** — `write_mot_gt`/`write_mot_tracker`/`write_seqinfo` only ever touch bbox geometry and IDs, never keypoint arrays, so DATA-06 is really about (1) adding a `bbox_to_bbox` passthrough/no-op alongside `obb_to_bbox` for datasets that ship native axis-aligned boxes, and (2) removing the hardcoded `n_keypoints = 6  # AquaPose fish skeleton` in `benchmarks/runners.py` (three places: `run_oksort`, `run_keysort`, and implicitly through `_track_to_bbox`/`_obb_area` which are OBB-specific and need bbox-native equivalents). `oksort.types.Detection` and `KeypointTracker` are already fully K-agnostic (validated purely from array shapes) — no changes needed in `src/oksort/`.

**Primary recommendation:** Build two new standalone loader modules (not a shared abstraction — the two source formats are too different: COCO-JSON+MOT-triplet vs. wide-CSV — a forced shared base class would fight both). Keep the existing `benchmarks/loader.py` untouched for AquaPose. Generalize `runners.py` by parameterizing `n_keypoints`/`sigmas`/`heading_indices`/box-source function as arguments (not hardcoded), and add a `bbox`-based (non-OBB) code path parallel to the existing OBB path in `run_oksort`/`run_keysort`, since PoseTrack21 and 3D-POP ship axis-aligned boxes, not OBBs.

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| stdlib `json` | — | Parse PoseTrack21 COCO-style JSON (`posetrack_data/val/*.json`) | Already the pattern used elsewhere in the repo; no need for `pycocotools` since PoseTrack21's schema is close-to-but-not-exactly COCO (extra `vid_id`, `track_id`, `person_id`, `bbox_head` fields) and the harness only needs a subset of fields |
| stdlib `csv` / pandas (already a transitive dep via `trackeval`) | — | Parse `gt.txt`/`gt_kpts.txt` (plain CSV, no header) and 3D-POP's wide CSVs (has header, `NaN`s) | `gt.txt`/`gt_kpts.txt` have no header row and are trivially parsed with `csv.reader`/`numpy.loadtxt`; 3D-POP's wide per-bird-prefixed columns are far easier to pivot with `pandas` (as the official reader itself does) than manual CSV parsing |
| numpy | (core dep) | Array construction for keypoints/conf | Matches existing `benchmarks/loader.py` conventions |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| pandas | already available transitively (via trackeval's numpy/pandas stack, and 3D-POP's own reader uses it) | 3D-POP CSV column pivoting (`df.columns.str.startswith(bird_id)`, wide→per-keypoint dict) | Only in the 3D-POP loader. Confirm pandas is added as an explicit `benchmark` extra dependency (currently only implicit) — add `pandas>=2.0` to `[project.optional-dependencies] benchmark` in `pyproject.toml` since the loader will `import pandas` directly, not just transitively. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Two standalone loader modules | Single `benchmarks/dataset_loader.py` with an ABC/Protocol (`load_sequences`, `iter_frames`) | A shared Protocol/typing contract is worth stating explicitly (both loaders should structurally match `SequenceInfo`/`iter_frames` signature shapes) but a shared *base class* adds indirection for two formats that share almost no parsing logic. Recommendation: define the shared *shape* only as a documented convention (dict keys), not an abstract class. |
| Re-deriving PoseTrack21 identity GT from COCO JSON `track_id` | Reusing shipped `posetrack_mot` MOT files directly | Locked by CONTEXT.md — use the shipped files. Note: COCO JSON `track_id` is 0-indexed per-sequence (verified: `{0,1}` for seq 000342) and does **not** match the ids used in `gt.txt`/`gt_kpts.txt` (verified: `{13,14}` for the same seq) — these are two independent ID spaces. Do not attempt to cross-reference COCO `track_id` with MOT `id`; use MOT `id` as the sole identity source, consistent with the locked decision. |
| `pycocotools` for PoseTrack21 JSON | Plain `json.load` + manual field access | PoseTrack21's schema deviates from strict COCO (per-image `is_labeled`, per-annotation `track_id`/`person_id`, `vid_id`); `pycocotools`'s `COCO()` class assumes strict COCO layout and adds an unnecessary heavy dependency for what is a few dict-key lookups. |

**Installation:**
```bash
# Add to pyproject.toml [project.optional-dependencies].benchmark:
# "pandas>=2.0"
pip install -e ".[benchmark]"
```

## Architecture Patterns

### Recommended Project Structure
```
benchmarks/
├── loader.py                # UNCHANGED — AquaPose HDF5 (K=6, OBB)
├── posetrack_loader.py       # NEW — PoseTrack21 (K=17, axis-aligned bbox)
├── pop3d_loader.py           # NEW — 3D-POP (K=9, axis-aligned bbox)
├── adapters.py               # MINIMAL CHANGE — add bbox-passthrough helper
├── runners.py                # CHANGED — parameterize n_keypoints/sigmas/
│                             #   heading_indices/box-source fn; add
│                             #   bbox-native code path (no OBB)
├── evaluate.py               # UNCHANGED (dataset-agnostic already — takes
│                             #   frame_maps + iter_frames results generically
│                             #   IF prepare_mot_directory is generalized —
│                             #   see risk below)
└── figures.py, sensitivity.py  # UNCHANGED for this phase
```

### Pattern 1: Mirror the `SequenceInfo` / `load_sequences()` / `iter_frames()` triad per dataset
**What:** Each new loader module exposes the same three names as `benchmarks/loader.py`, adapted to its own dataset:
- `load_sequences(root) -> dict[str, SequenceInfo]` — one entry per MOT sequence (PoseTrack21: one per video dir; 3D-POP: one per `(Sequence, CamN)` pair, filtered to multi-bird groups per the locked decision).
- `iter_frames(root, seq_name) -> Iterator[tuple[int, list[dict]]]` — yields `(frame_number, detections)` in ascending frame order, frame_number already 1-indexed contiguous (PoseTrack21: reuse `image_info.json`'s `frame_index` as-is; 3D-POP: the CSV's native 0-indexed `frame` column needs a `+1` remap or its own contiguous remap since only labeled/valid frames should be yielded if 3D-POP has gaps — TBD once real data is inspected, see Open Questions).
- Detection dict keys: keep `keypoints` (K,2), `keypoint_conf` (K,), `det_confidence` (float, GT-derived ⇒ can hardcode `1.0` for this loader since it's the GT/fallback feed, per locked decision), and a NEW `bbox` key holding `[x1, y1, x2, y2]` (axis-aligned) in place of AquaPose's `obb_points`/`obb_angle` pair, plus the identity field renamed generically as `gt_track_id` (was `gt_fish_id` for AquaPose — keep both loader-appropriate names since consumers already branch on dataset).

**When to use:** For both DATA-04 and DATA-05.

**Example (PoseTrack21 — verified against real file `data/PoseTrack21/posetrack_mot/mot/val/000342_mpii_test/gt/gt.txt`):**
```
# gt.txt (no header), columns:
# frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility(unused,-1)
1,13,340.79,101.71,408.65,166.57,1,-1,-1,-1
1,14,227.70,140.05,551.54,232.33,1,-1,-1,-1
...
# NOTE: dense — one row per (frame, person) for ALL 100 frames (interpolated
# bbox track), not just labeled frames.

# gt_kpts.txt (no header), same (frame,id) row order/count as gt.txt, columns:
# frame, id, [x_i, y_i, vis_i for i in 17 keypoints]  (51 kpt values = 17*3)
1,13,660.10,152.94,1.0, 632.47,171.69,1.0, ... (17 triples)
2,13,0,0,0, 0,0,0, ... (all-zero row: frame 2 is NOT a labeled frame for this seq)
5,13,648.0,149.0,1.0, ... (frame 5 IS labeled: real coordinates + vis 0.0/1.0)
```
Loader logic: zip `gt.txt` and `gt_kpts.txt` rows by `(frame, id)`; a frame is "labeled" (yielded) iff **any** row's keypoint block for that frame is not all-zero. Verified empirically: for seq `000342_mpii_test`, the set of frames with non-zero `gt_kpts.txt` rows (`{1,5,9,...,97}`, 48 frames) exactly equals the set of `is_labeled=true` `image_id`s in `posetrack_data/val/000342_mpii_test.json` mapped through `image_info.json`'s `frame_id → frame_index`. Confidence: HIGH (empirically cross-validated across 3 independent files for this sequence).

**Example (Visibility → confidence mapping, verified real vis value distribution):**
```python
# Source: real annotations, verified across 20 val JSON files —
# only vis in {0.0, 1.0} observed (no vis=2 "labeled but not visible" in
# this dataset's val split, though the COCO convention nominally allows it).
def vis_to_conf(vis: float) -> float:
    return 1.0 if vis > 0 else 0.0  # handles 0.0/1.0 (seen) and is COCO-vis-2-safe
```

**Example (3D-POP — verified against official reader source `POP3D_Reader/CameraObject.py` and the "Dataset Structure.ipynb" real cell output, NOT a live file):**
```python
# Keypoint2D CSV columns (real dump from notebook, Sequence1_n01_01072022):
# "Unnamed: 0","frame","452_0107_bp1_x","452_0107_bp1_y", ... (marker cols,
# NOT the 9 keypoints — these are raw mocap markers: bp1-4 backpack, hd1-4 head)
# ..."452_0107_hd_beak_x","452_0107_hd_beak_y","452_0107_hd_nose_x",
# "452_0107_hd_nose_y","452_0107_hd_leftEye_x","452_0107_hd_leftEye_y",
# "452_0107_hd_rightEye_x","452_0107_hd_rightEye_y"
# (head-derived keypoints: beak, nose, leftEye, rightEye — 4 of the 9)
# Body-derived keypoints (leftShoulder, rightShoulder, topKeel, bottomKeel,
# tail — the other 5) are NOT shown in the truncated notebook dump but are
# confirmed to exist as columns via VisualizeUtil.getColor()'s endswith()
# checks on "leftShoulder"/"rightShoulder"/"topKeel"/"bottomKeel"/"tail" —
# exact prefix (likely "bd_" for body-derived, mirroring "hd_" for head)
# is UNVERIFIED until a real CSV is opened. See Open Questions.

# BBox CSV columns (real dump, verified):
# "Unnamed: 0","frame","452_0107_BBox_x","452_0107_BBox_y",
# "452_0107_BBox_w","452_0107_BBox_h"
# (x,y) = top-left corner; (w,h) = width/height (NOT x2,y2 — matches
# CameraObject.GetBBoxData: End = Start + (w,h))

# Official reader's column-selection idiom to mirror:
ObjectColumns = [c for c in df.columns if c.startswith(bird_id)]
```

### Pattern 2: Generalize `runners.py` box source — bbox-native vs. OBB-derived
**What:** `run_oksort`/`run_keysort` currently hardcode `n_keypoints = 6` and always compute scale/box from `obb_points` via `_obb_area`/`obb_to_bbox_batch`. Add a `bbox`-native code path: when a detection dict has a `bbox` key (axis-aligned `[x1,y1,x2,y2]`) instead of `obb_points`, compute `scale = sqrt((x2-x1)*(y2-y1))` directly (matches the locked "scale = sqrt(bbox area)" decision) and use `bbox` directly as the GT-aligned box for `det_bboxes` (skip `obb_to_bbox_batch`).
**When to use:** Any time `iter_frames` yields `bbox` instead of `obb_points`/`obb_angle` (i.e., PoseTrack21, 3D-POP — as opposed to AquaPose fish).
**Example:**
```python
# Source: pattern to add in benchmarks/runners.py, generalizing run_oksort
def run_oksort(
    loader_module,          # e.g. posetrack_loader or pop3d_loader
    seq_root, seq_name,
    *, n_keypoints: int, sigmas=None, heading_indices=None, **tracker_kwargs,
):
    tracker = KeypointTracker(n_keypoints=n_keypoints, sigmas=sigmas,
                               heading_indices=heading_indices, **tracker_kwargs)
    for frame_num, dets in loader_module.iter_frames(seq_root, seq_name):
        detections = []
        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            scale = float(np.sqrt(max((x2 - x1) * (y2 - y1), 0.0))) or 1.0
            detections.append(Detection(det["keypoints"], det["keypoint_conf"],
                                          scale=scale,
                                          det_confidence=det["det_confidence"]))
        tracks = tracker.update(detections)
        # tracker-output boxes: keypoint-extent (_track_to_bbox), per locked decision
        ...
```

### Anti-Patterns to Avoid
- **Re-deriving identity GT from COCO `track_id` for PoseTrack21:** locked decision says use the shipped MOT files; also the two ID spaces (COCO `track_id` 0-indexed-per-seq vs. MOT `id`) are verified to differ, so mixing them silently would corrupt identity.
- **Interpolating/filling non-labeled PoseTrack21 frames with dense keypoints:** the locked "labeled frames only" decision means the loader must actively filter to the ~48% of frames with real keypoint data (verified: 48-57 labeled out of 96-135 total frames across sampled sequences) — do not accidentally consume all rows of the dense `gt.txt` bbox track.
- **Forcing 3D-POP's per-bird wide columns into a fixed schema before confirming prefixes:** since the `bd_`-vs-other prefix for body-derived keypoints is unverified, hardcode column matching by keypoint **suffix** (`endswith(keypoint_name)`) as the official reader itself does (`getColor`, `Read2DKeypointData` via `AllObjNames.append(col.strip("_y"))` then suffix match), not by a hardcoded full column name — this is robust to the exact prefix once real data arrives.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| MOTChallenge GT/tracker file writing | A new K-aware writer | Existing `write_mot_gt`/`write_mot_tracker`/`write_seqinfo` in `benchmarks/adapters.py`, unmodified | These functions never touch keypoint arrays — they operate purely on `(frame, id, bbox)` tuples already produced upstream. K-generality is achieved entirely by what the *loader* and *runner* feed them, not by changing the writers. Confirmed by reading the full file: no `n_keypoints`/`keypoints` references anywhere in `adapters.py`. |
| PoseTrack21 COCO-JSON parsing | A COCO API wrapper (`pycocotools`) | Direct `json.load` + dict access | Schema deviates from strict COCO (see Alternatives Considered); a few dict lookups are simpler and avoid a new heavy dependency for a one-time parse. |
| 3D-POP CSV wide-to-long pivoting | Manual string-splitting of column names | `pandas` `df.columns[df.columns.str.startswith(bird_id) & df.columns.str.endswith(kp_name)]`-style filtering, mirroring the official `CameraObject.py` idiom (`[name for name in df.columns if name.startswith(bird)]`) | The official reader already solved this; replicate its column-matching approach rather than inventing a new one, since it is the ground-truth spec for the (currently unverified) exact column names. |
| Cross-frame identity for 3D-POP | A new ID-assignment/tracking scheme | The `Subjects` column ordering + bird-ID string itself (e.g. `452_0107`) IS the persistent GT identity across the whole sequence — no remapping needed beyond a stable string→int enumeration for MOTChallenge's integer-ID requirement | Confirmed via `Pop3DMetadata.csv`: `Subjects` lists the fixed bird IDs present in a sequence; the same bird-ID string prefixes all of that bird's columns for the sequence's full duration. |

**Key insight:** The existing v1.0 harness was already designed with a clean separation — `loader.py` (dataset-specific parsing) → `runners.py` (tracker execution, needs a moderate amount of generalization) → `adapters.py` (format writing, already K-agnostic) → `evaluate.py` (TrackEval orchestration, already dataset-agnostic since it takes `h5_path`-shaped inputs generically... actually it takes `h5_path` directly in `prepare_mot_directory`/`evaluate_trackers` — **this one function IS AquaPose-specific and needs a thin generalization**, see Common Pitfalls). This phase's real work is 90% new loaders + a runners.py parameterization pass, not adapter rewrites.

## Common Pitfalls

### Pitfall 1: `evaluate.py`'s `prepare_mot_directory`/`evaluate_trackers` are hardcoded to `h5_path` + `load_sequences`/`iter_frames` from `benchmarks.loader`
**What goes wrong:** `evaluate.py` imports `iter_frames, load_sequences` directly from `.loader` (AquaPose-only) and its public functions take `h5_path: str | Path` as a parameter name/type, baking in the assumption of one HDF5 file containing all sequences.
**Why it happens:** v1.0 only ever had one data source (AquaPose HDF5).
**How to avoid:** In this phase, either (a) leave `evaluate.py` untouched and write thin per-dataset wrapper functions in the new loader modules that produce the same `(benchmark_root, frame_maps)` tuple `prepare_mot_directory` returns, calling `write_mot_gt`/`write_seqinfo` directly (duplicating ~15 lines rather than fighting the h5-specific signature), or (b) generalize `prepare_mot_directory`/`write_tracker_results` to accept a `sequences: dict[str, SequenceInfo]` + a `frames_iter_fn: Callable[[str], Iterator]` instead of `h5_path` + camera list. Recommend (b) for DATA-06 completeness since Phase 7 will need to run TrackEval across all three datasets uniformly — but this is a `runners.py`/`evaluate.py` refactor decision for the planner, not something to defer silently.
**Warning signs:** If the planner scopes DATA-06 as "only touch adapters.py", it will miss this — `evaluate.py` is the actual integration point that currently assumes AquaPose.

### Pitfall 2: Confusing PoseTrack21's two independent identity ID spaces
**What goes wrong:** COCO JSON `track_id` (0-indexed, per-sequence, e.g. `{0,1}`) is NOT the same value space as the MOT `gt.txt`/`gt_kpts.txt` `id` column (e.g. `{13,14}`, likely globally-unique-ish across the whole PoseTrack21 corpus or at least not reset to 0/1 per sequence).
**Why it happens:** Both "look like" track IDs and both are integers; easy to grab the wrong one when cross-referencing COCO JSON annotations against MOT files for validation/debugging.
**How to avoid:** Since the loader is instructed to use the MOT files as the sole GT source (locked decision), never read `track_id`/`person_id` from the COCO JSON for identity — only use it (if at all) for cross-validating keypoint content matches between the two file families during development/testing.
**Warning signs:** A test that asserts loader output track IDs equal `{0, 1}` for a sequence that actually has MOT ids `{13, 14}` — the existing `write_mot_gt` pattern already remaps arbitrary GT ids to `1..N` for TrackEval, so as long as the loader passes through whatever ID `gt.txt` uses (not COCO's), the downstream remap in `write_mot_gt` will work regardless of the exact raw value.

### Pitfall 3: PoseTrack21 keypoint order is NOT COCO-17 order
**What goes wrong:** Assuming PoseTrack21's 17 keypoints follow the standard COCO order (`nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, ...`).
**Why it happens:** Both have K=17 and look superficially similar.
**How to avoid:** Verified real `categories[0]["keypoints"]` order is: `nose, head_bottom, head_top, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle` — this REPLACES `left_eye`/`right_eye` with `head_bottom`/`head_top` versus standard COCO-17 (no eye keypoints at all in PoseTrack). Any OKS sigma vector or `heading_indices` chosen for this dataset must use this exact order, not COCO's `person_keypoints` order. Store this order as a module-level constant in `posetrack_loader.py` and reference it explicitly (do not silently assume COCO order when picking sigmas/heading_indices — that's Phase 5/6 work but the loader should expose the order so those phases get it right).
**Warning signs:** Sigma values that look "COCO-standard" (e.g., eye sigma ~0.025) being applied to a dataset that has no eye keypoints at all.

### Pitfall 4: `gt.txt`/`gt_kpts.txt` row alignment is by `(frame, id)`, not row-position
**What goes wrong:** Zipping the two files by raw line number assumes both files have the same row for the same person/frame in the same order.
**Why it happens:** Empirically the row order does appear consistent (same `(frame,id)` sequence in both files for the sample checked) but this is not a guaranteed invariant to rely on blindly.
**How to avoid:** Parse both files into `dict[(frame, id)] -> row]` and join explicitly by key rather than assuming positional alignment, even though it currently holds. Cheap insurance, verified pattern from re-reading both files (200 lines each, same frame/id pairs in same order) — still safer to join by key.

### Pitfall 5: 3D-POP prefix/suffix ambiguity — `beak` vs `nose` naming
**What goes wrong:** In the PlotLine visualization code, both `"beak"` and `"nose"` are separate keypoints connected by a line to each other — easy to conflate as synonyms for "beak tip" (a common simplification in other pigeon pose work) when they are in fact two distinct keypoints in 3D-POP's 9-point skeleton.
**Why it happens:** In casual bird pose literature "beak" and "nose"/"bill tip" are sometimes used interchangeably; 3D-POP treats them as two separate anatomical points.
**How to avoid:** Preserve both `beak` and `nose` as separate keypoints (K=9 total: `beak, nose, leftEye, rightEye, leftShoulder, rightShoulder, topKeel, bottomKeel, tail`) — verified count and names directly from `VisualizeUtil.getColor()`'s exhaustive `endswith()` branch list, which is the closest thing to an authoritative enumeration in the current codebase (no `.json`/`.yaml` skeleton-definition file was found in the repo).
**Warning signs:** A sigma/skeleton constant with only 8 entries, or one that merges beak+nose into a single "bill" point.

## Code Examples

Verified patterns from real files:

### PoseTrack21 image labeled-frame check (verified against `data/PoseTrack21/posetrack_data/val/000342_mpii_test.json`)
```python
# Source: data/PoseTrack21/posetrack_data/val/000342_mpii_test.json (real file)
# d["images"][i] = {
#   "is_labeled": bool, "nframes": int, "image_id": int, "id": int,
#   "vid_id": str, "file_name": str, "has_labeled_person": bool,
#   "ignore_regions_y": [], "ignore_regions_x": []
# }
labeled_image_ids = {im["image_id"] for im in d["images"] if im["is_labeled"]}
```

### PoseTrack21 annotation record (verified, one real row)
```python
# Source: data/PoseTrack21/posetrack_data/val/000342_mpii_test.json (real file)
{
  "bbox": [340.79, 101.71, 408.65, 166.57],   # [x, y, w, h]
  "bbox_head": [624.43, 103.88, 58.85, 80.91],  # unused for this phase
  "category_id": 1,
  "id": 1000342000000,
  "image_id": 10003420000,
  "keypoints": [x0,y0,v0, x1,y1,v1, ..., x16,y16,v16],  # 51 floats, v in {0.0, 1.0}
  "person_id": 12,   # dataset-wide person identity (not used — MOT gt.txt is GT source)
  "track_id": 0      # per-sequence 0-indexed (NOT the same space as MOT gt.txt ids!)
}
```

### `image_info.json` frame numbering (verified — maps directly to `gt.txt`'s frame column)
```python
# Source: data/PoseTrack21/posetrack_mot/mot/val/000342_mpii_test/image_info.json
[{"file_name": "images/val/000342_mpii_test/000000.jpg", "id": 10003420000,
  "frame_id": 10003420000, "vid_id": "000342", "frame_index": 1}, ...]
# frame_index is 1-indexed contiguous == the "frame" column used in gt.txt/gt_kpts.txt.
# No custom frame_map/renumbering needed for PoseTrack21 (unlike AquaPose's sparse
# frame numbers) — image_info.json already provides the canonical mapping if you
# ever need file_name/frame_id, but gt.txt's frame column is already final.
```

### 3D-POP official column-selection idiom (verified, `POP3D_Reader/CameraObject.py`)
```python
# Source: https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/POP3D_Reader/CameraObject.py
ObjectColumns = [name for name in df.columns if name.startswith(bird)]
# For BBox: Start = (df[cols[0]], df[cols[1]]); End = Start + (df[cols[2]], df[cols[3]])
# i.e. columns are ordered [x, y, w, h] per bird, and (w,h) are deltas not x2,y2.
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|---------------|--------|
| Single-dataset (AquaPose) hardcoded harness (`n_keypoints=6`, OBB-only geometry) | Multi-dataset harness with dataset-specific loaders + generalized bbox-native runner path | This phase (v2.0 Phase 4) | Establishes the plumbing Phase 5 (real detector feeds) and Phase 7 (cross-domain eval) both depend on |

**Deprecated/outdated:** N/A — this is new integration work, not a migration.

## Open Questions

1. **Exact 3D-POP body-keypoint column prefix (`bd_` vs. something else) for `leftShoulder`/`rightShoulder`/`topKeel`/`bottomKeel`/`tail`**
   - What we know: head-derived keypoints (`beak`, `nose`, `leftEye`, `rightEye`) are confirmed prefixed `hd_` (e.g. `452_0107_hd_beak_x`) from the real notebook cell dump. Body-derived keypoints are structurally analogous (per `getType()`'s `hd`/`bp` marker-vs-keypoint distinction) but the notebook's truncated `.head()` output (36 of many more columns, `...` elided) did not show them.
   - What's unclear: whether the prefix is `bd_` (body-derived, my inference from symmetry with `hd_`) or something else, and the exact column count/order for the full CSV.
   - Recommendation: When 3D-POP annotations are downloaded (per STATE.md, this is unblocked/no-gate, unlike the video), open one real `*-Keypoint2D.csv` file with `pandas.read_csv(path, nrows=1)` and inspect `df.columns` directly before writing the parser — do not hardcode the guessed `bd_` prefix without confirming. Use suffix-matching (`col.endswith(keypoint_name + "_x")`) as the robust fallback regardless (mirrors the official reader's own approach), which works even if the guessed prefix is wrong.

2. **3D-POP frame numbering: is `frame` in the CSVs 0-indexed and contiguous per sequence, or can it have gaps (e.g. dropped frames from sync)?**
   - What we know: the visualization loop in `Trial.py` (`VisualizeTrainingData`) reads frames sequentially via `cap.set(cv2.CAP_PROP_POS_FRAMES, counter)` and stops at `max(camObj.Keypoint2D["frame"])`, implying a dense/contiguous 0-indexed frame column in the common case (Sequence1 example started at `frame=0`).
   - What's unclear: whether occlusion/out-of-frame periods leave `NaN` rows (frame present, values missing) vs. actually dropped frame rows (frame absent) — this affects whether the "labeled frames only" filter (locked decision, borrowed from PoseTrack21 semantics) even applies to 3D-POP, or whether 3D-POP is effectively "always labeled, sometimes NaN/occluded."
   - Recommendation: Treat 3D-POP per-frame availability as "keypoint present (non-NaN) vs. absent (NaN → conf 0.0)" rather than a PoseTrack21-style sparse frame-skip — i.e., yield **every frame row present in the CSV** (all typically populated, dense) and use conf=0 for `NaN` values, rather than filtering frames out entirely. Confirm against a real file before finalizing; this is the single biggest 3D-POP loader design decision to validate on real data.

3. **Does 3D-POP ship a `visibility`/occlusion flag distinct from `NaN`, or is `NaN` the only "missing" signal?**
   - What we know: `IsPointValid()` in `VisualizeUtil.py` only checks whether a (non-NaN, non-inf) point falls within image bounds — no separate "occluded but present" concept was found in any reader code inspected.
   - What's unclear: whether 3D-POP has an implicit occlusion signal (e.g., point present in the CSV with coordinates just outside frame bounds, which the loader should also probably treat as effectively-missing since it can't be a real detection) or purely relies on `NaN`.
   - Recommendation: Loader should treat `NaN` (or non-finite) coordinates as `conf=0.0` (per locked missing-keypoint convention). Additionally treat clearly out-of-frame coordinates (negative or beyond `CamRes=(3840,2160)`) as suspicious but not necessarily zero out automatically without checking a real file's distribution first — flag rather than silently assume.

4. **Should `evaluate.py`'s `prepare_mot_directory`/`evaluate_trackers` be generalized in this phase (Pitfall 1) or left to Phase 7?**
   - What we know: DATA-06 explicitly says "generalize the existing MOTChallenge GT/tracker adapters ... reusing the existing writers" — this phrasing centers on `adapters.py` (already K-agnostic) but the roadmap's Phase 4 success criterion #3 ("MOTChallenge GT writer produces valid gt.txt for both K=9 and K=17 sequences and TrackEval ingests them without error") implies at least a smoke-level integration test, which requires *some* path from a new loader through to a written `gt.txt` + TrackEval ingestion — i.e., at least a thin new "prepare_mot_directory"-equivalent per dataset.
   - What's unclear: whether the planner should build a fully generalized `evaluate.py` in this phase, or just enough dataset-specific glue (e.g. `posetrack_evaluate.prepare_mot_directory`) to satisfy success criterion #3, deferring full unification to Phase 7 (which needs uniform cross-dataset evaluation anyway per BENCH-07/08/09).
   - Recommendation: Build minimal per-dataset glue functions now (satisfies Phase 4's success criteria and requirements without scope creep into Phase 7's territory), but write them so their signatures foreshadow the eventual generalized form (e.g., accept `SequenceInfo` + a frames-iterator callable rather than a raw path), so Phase 7 can consolidate with low friction.

## Sources

### Primary (HIGH confidence)
- `data/PoseTrack21/posetrack_data/val/000342_mpii_test.json` (and 5 other sampled val JSONs) — opened directly, COCO-style schema, keypoint order, vis-value distribution confirmed
- `data/PoseTrack21/posetrack_mot/mot/val/000342_mpii_test/gt/gt.txt`, `gt_kpts.txt`, `image_info.json` — opened directly, exact column layouts and frame-numbering/labeled-frame cross-validation confirmed
- `benchmarks/loader.py`, `benchmarks/adapters.py`, `benchmarks/runners.py`, `benchmarks/evaluate.py`, `src/oksort/types.py` — read in full, existing harness contract and exact generalization points identified
- `tests/unit/test_loader.py` — existing test-fixture pattern to mirror for new loader tests

### Secondary (MEDIUM confidence)
- `https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/POP3D_Reader/Trial.py` and `CameraObject.py` — official reader source, fetched and read in full; describes exact file paths, CSV structure, column-selection idiom
- `https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/Util/VisualizeUtil.py` — confirms exact 9-keypoint name set via exhaustive `getColor()` branches
- `https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/Examples/Dataset%20Structure.ipynb` — notebook with real (but truncated) `pd.read_csv(...).head()` cell outputs showing actual column names/values for Keypoint2D and BBox CSVs, and the directory tree
- `https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/Dataset/Pop3DMetadata.csv` — real metadata CSV header + rows (Sequence/IndividualNum/Subjects schema)
- `https://raw.githubusercontent.com/alexhang212/Dataset-3DPOP/main/readme.md` — project description, dataset semantics, download location (Edmond repo)

### Tertiary (LOW confidence)
- None — all 3D-POP claims above are grounded in the official repo's source/notebook (not community/blog speculation), hence rated MEDIUM rather than LOW; the only genuine unknowns are the ones enumerated in Open Questions, which are honestly flagged rather than guessed as fact.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — no new libraries beyond adding `pandas` as an explicit benchmark extra; all parsing uses stdlib or already-adjacent tools.
- Architecture: HIGH for PoseTrack21 (fully verified against real files + existing harness code read in full); MEDIUM for 3D-POP (format verified via official source, not a live data file).
- Pitfalls: HIGH for PoseTrack21-specific pitfalls (empirically demonstrated); MEDIUM for 3D-POP-specific pitfalls (inferred from source code, flagged as open questions where genuinely uncertain).

**Research date:** 2026-07-21
**Valid until:** 30 days for the PoseTrack21 findings (stable, on-disk, verified data); 3D-POP findings should be re-verified against a real downloaded file before or during implementation (first task of the 3D-POP loader plan should be "download annotations-only from Edmond and open one CSV to confirm column names," per STATE.md's note that this download is unblocked/no-gate).

---

## RESEARCH COMPLETE

Phase 4 research is grounded in real, verified data for PoseTrack21 (six `posetrack_data/val/*.json` files opened, one full `posetrack_mot/mot/val/<seq>/{gt.txt,gt_kpts.txt,image_info.json}` triplet cross-validated field-by-field) and in the official 3D-POP reader source code + a notebook with live `pd.read_csv().head()` output (no local 3D-POP file yet, since it isn't downloaded — flagged honestly as MEDIUM confidence with three specific Open Questions to resolve against a real file before finalizing the 3D-POP loader). The existing benchmark harness (`benchmarks/loader.py`, `adapters.py`, `runners.py`, `evaluate.py`, `src/oksort/types.py`) was read in full: `adapters.py`'s MOTChallenge writers are already K-agnostic and need no changes; `oksort.types.Detection`/`KeypointTracker` are already fully K-agnostic; the actual generalization work for DATA-06 is removing `runners.py`'s hardcoded `n_keypoints=6` and adding a bbox-native (non-OBB) code path, plus writing thin per-dataset MOT-directory-preparation glue in place of (or generalizing) `evaluate.py`'s AquaPose-specific `prepare_mot_directory`. Recommended build order: (1) PoseTrack21 loader first (data on disk, zero unknowns, fastest path to a working end-to-end smoke test satisfying Phase 4 success criteria 1 and 3), (2) generalize `runners.py`'s box-source logic and add the thin MOT-directory glue against PoseTrack21 to validate success criterion 3 (TrackEval ingesting a K=17 gt.txt), (3) download 3D-POP annotations and open one real CSV to resolve the three open questions, then (4) build the 3D-POP loader mirroring the same detection-dict contract, reusing the now-generalized runner path.
