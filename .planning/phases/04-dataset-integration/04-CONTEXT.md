# Phase 4: Dataset Integration - Context

**Gathered:** 2026-07-21
**Status:** Ready for planning

> Note: gray areas were presented; the user opted not to deliberate and delegated to the recommended defaults below. These are locked as Claude's-discretion decisions — the planner may refine within them but should not re-ask the user.

<domain>
## Phase Boundary

Load PoseTrack21 (human, K=17) and 3D-POP (pigeon, K=9) into the benchmark harness as per-frame detections carrying keypoints, per-keypoint confidence, scale, and cross-frame identity GT, and generalize the existing MOTChallenge GT/tracker adapters to arbitrary K. Loaders parallel the v1 AquaPose HDF5 loader (`benchmarks/loader.py`) and reuse the adapter/writer pattern (`benchmarks/adapters.py`).

Out of this phase: generating real detector outputs with confidence (Phase 5), computing metrics (Phase 7), the sigma-estimation utility (Phase 6).

</domain>

<decisions>
## Implementation Decisions

### Sequence granularity & splits
- **PoseTrack21:** use the **val split** as the eval set (test labels are withheld by the benchmark). Each PoseTrack21 video = one MOT sequence. Prefer reusing the shipped `posetrack_mot/mot/val/<seq>/gt/gt.txt` + `image_info.json` directly rather than regenerating identity GT from the COCO JSON.
- **3D-POP:** treat each of the 4 synchronized camera views as a **separate 2D sequence** (mirrors the AquaPose per-camera design). Focus on **multi-individual groups (2/5/10 birds)** for meaningful MOT; single-bird (1) sequences optional as a trivial sanity check.
- **Labeled frames only:** evaluate on the frames the dataset actually annotates (PoseTrack21 labels the middle 30 frames + every 4th frame). The loader yields only labeled frames, consistent with the v1 sparse-frame `frame_map` remapping.

### Confidence & missing-keypoint semantics
- This loader emits **GT-derived** detections that serve as the identity/GT source (and a GT-based fallback feed). The realistic noisy detector feed with graduated confidence is Phase 5 — this loader defines the `(K,2)` + `keypoint_conf (K,)` contract that Phase 5's estimator output must match.
- **PoseTrack21 visibility → confidence:** labeled keypoints (vis 1 or 2) → `conf = 1.0` (GT is certain); unlabeled (vis 0) → `conf = 0.0`. Keep the mapping binary here; graduated/soft confidence is the detector feed's job in Phase 5.
- **Missing/unlabeled keypoints** (e.g., PoseTrack ears, or occluded pigeon points): keep the full length-K array, set `conf = 0.0` so OKS down-weights them, and place a safe coordinate (0.0) that never participates because its weight is zero.

### GT box source for TrackEval
- **GT boxes:** use the datasets' **provided bounding boxes** (PoseTrack21 person boxes from `posetrack_mot` gt.txt; 3D-POP provided bboxes), not keypoint-extent — so GT matches what the benchmarks intend.
- **Tracker-output boxes:** keypoint-extent of the track (consistent with how OKSort tracks are boxed), following the v1 `_track_to_bbox` pattern.
- Accept the minor GT-vs-output box-source asymmetry: **keypoint-HOTA (Phase 7) is the primary metric**; box HOTA/MOTA/IDF1 is secondary and less sensitive to exact box geometry than fish OBBs were.

### Scale definition
- `scale = sqrt(bbox area)` per detection, matching the **COCO OKS convention** for human/animal keypoints (v1 fish used sqrt(OBB area)). The existing `oks_cost_matrix` already clamps scale to a floor of 1.0.

### Claude's Discretion
- Exact file/API shape of the new loaders (mirror `benchmarks/loader.py`: a `load_sequences()` + `iter_frames()` pair per dataset, or a small shared abstraction).
- Whether to add a thin dataset-abstraction layer vs. two standalone loaders.
- 3D-POP annotation parsing specifics (its reader class / CSV vs the 3DPOP reader) and PoseTrack21 JSON parsing details.
- How `n_keypoints`, `heading_indices`, and per-dataset sigmas are threaded through the runners (K=17 COCO vs K=9 pigeon).

</decisions>

<specifics>
## Specific Ideas

- Reuse the v1 harness contract end-to-end: the loaders should yield the same per-frame detection-dict shape as `benchmarks/loader.iter_frames` (keypoints, keypoint_conf, scale/bbox source, det_confidence, gt identity), so `runners.py` and `evaluate.py` extend rather than fork.
- PoseTrack21 ships MOTChallenge GT already — lean on it instead of re-deriving.

**Data on disk (2026-07-21):** PoseTrack21 **annotations are downloaded and verified** at `data/PoseTrack21/` (gitignored, ~948 MB): `posetrack_data/{train:593, val:170}/*.json`, `posetrack_mot/mot/val/` (170 seqs, each `gt/gt.txt` + `gt/gt_kpts.txt`), `posetrack_person_search/`. Build/test the loader against the **val** split. Images are NOT downloaded (deferred to Phase 5 — needs disk + posetrack.net). 3D-POP not yet downloaded (free from the Max Planck Edmond repo, no gate).

</specifics>

<deferred>
## Deferred Ideas

- Real pose-estimator detection feeds with graduated confidence (YOLO11-pose/RTMPose; 3D-MuPPET pigeon) — **Phase 5**.
- Keypoint-HOTA + box HOTA + statistical significance — **Phase 7**.
- Sigma-estimation utility — **Phase 6**.
- Additional animal datasets (APT-36K, 3D-ZeF) — future milestone (BENCH-10).

</deferred>

---

*Phase: 04-dataset-integration*
*Context gathered: 2026-07-21*
