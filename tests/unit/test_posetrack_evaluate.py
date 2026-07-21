"""End-to-end smoke test: PoseTrack21 K=17 sequence -> gt.txt -> TrackEval.

Proves Phase 4 Success Criterion 3's K=17 half: a real PoseTrack21 val
sequence flows through the generalized MOT-directory glue and TrackEval
ingests the resulting gt.txt + OKSort tracker output without error. Skips
cleanly when the dataset or trackeval is unavailable so the default
(non-benchmark) test run stays green.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

trackeval = pytest.importorskip("trackeval")

from benchmarks import posetrack_loader  # noqa: E402
from benchmarks.adapters import write_mot_gt_bbox, write_mot_tracker  # noqa: E402
from benchmarks.evaluate import (  # noqa: E402
    prepare_mot_directory_generic,
    run_trackeval,
    write_tracker_results,
)
from benchmarks.runners import run_oksort  # noqa: E402

pytestmark = [pytest.mark.slow]

POSETRACK_VAL_ROOT = Path("data/PoseTrack21/posetrack_mot/mot/val")
SEQ_NAME = "000342_mpii_test"

if not POSETRACK_VAL_ROOT.exists():
    pytest.skip(
        "data/PoseTrack21/posetrack_mot/mot/val not found on disk",
        allow_module_level=True,
    )


class TestPosetrackTrackevalSmoke:
    """K=17 end-to-end smoke: PoseTrack21 val sequence -> TrackEval."""

    def test_gt_txt_written_and_k_agnostic_row_format(self, tmp_path: Path) -> None:
        sequences = posetrack_loader.load_sequences(POSETRACK_VAL_ROOT)
        assert SEQ_NAME in sequences

        benchmark_root, frame_maps = prepare_mot_directory_generic(
            tmp_path,
            sequences,
            [SEQ_NAME],
            iter_frames_fn=lambda seq: posetrack_loader.iter_frames(
                POSETRACK_VAL_ROOT, seq
            ),
            gt_writer=write_mot_gt_bbox,
        )

        gt_path = benchmark_root / "gt" / "mot_challenge" / SEQ_NAME / "gt" / "gt.txt"
        assert gt_path.exists()
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) > 0
        for line in lines:
            # MOT row format (9 comma fields) regardless of K -- the
            # writer never touches keypoint arrays.
            assert len(line.split(",")) == 9

        assert SEQ_NAME in frame_maps
        assert len(frame_maps[SEQ_NAME]) == sequences[SEQ_NAME].n_frames

    def test_trackeval_ingests_k17_gt_and_tracker_output(self, tmp_path: Path) -> None:
        sequences = posetrack_loader.load_sequences(POSETRACK_VAL_ROOT)

        benchmark_root, frame_maps = prepare_mot_directory_generic(
            tmp_path,
            sequences,
            [SEQ_NAME],
            iter_frames_fn=lambda seq: posetrack_loader.iter_frames(
                POSETRACK_VAL_ROOT, seq
            ),
            gt_writer=write_mot_gt_bbox,
        )

        tracker_result = run_oksort(
            POSETRACK_VAL_ROOT,
            SEQ_NAME,
            loader_module=posetrack_loader,
            n_keypoints=posetrack_loader.N_KEYPOINTS,
            det_thresh=0.1,
            n_init=1,
        )

        write_tracker_results(
            benchmark_root,
            "OKSort",
            [SEQ_NAME],
            {SEQ_NAME: tracker_result},
            frame_maps,
        )
        # write_mot_tracker is already K-agnostic; call directly too, to
        # confirm the tracker output path is exercised identically.
        write_mot_tracker(
            benchmark_root,
            SEQ_NAME,
            "OKSort",
            tracker_result.per_frame_results,
            frame_maps[SEQ_NAME],
        )

        metrics = run_trackeval(benchmark_root, [SEQ_NAME], ["OKSort"])

        assert "OKSort" in metrics
        assert SEQ_NAME in metrics["OKSort"]
        seq_metrics = metrics["OKSort"][SEQ_NAME]
        for key in ("HOTA", "MOTA", "IDF1"):
            assert key in seq_metrics
            assert math.isfinite(seq_metrics[key])
