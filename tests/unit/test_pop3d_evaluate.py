"""End-to-end smoke test: 3D-POP K=9 fixture sequence -> gt.txt -> TrackEval.

Proves the K=9 half of Phase 4 Success Criterion 3: a synthetic 3D-POP
fixture sequence (built in tmp_path -- no raw 3D-POP dataset required)
flows through the SAME generalized MOT-directory glue
(prepare_mot_directory_generic + write_mot_gt_bbox) and run_oksort
bbox-native path used by the K=17 PoseTrack21 smoke test
(test_posetrack_evaluate.py), and trackeval ingests the resulting gt.txt +
OKSort tracker output without error, returning finite HOTA/MOTA/IDF1.
Skips cleanly when trackeval is unavailable so the default (non-benchmark)
test run stays green.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

trackeval = pytest.importorskip("trackeval")

from benchmarks import pop3d_loader  # noqa: E402
from benchmarks.adapters import write_mot_gt_bbox, write_mot_tracker  # noqa: E402
from benchmarks.evaluate import (  # noqa: E402
    prepare_mot_directory_generic,
    run_trackeval,
    write_tracker_results,
)
from benchmarks.runners import run_oksort  # noqa: E402
from tests.unit.test_pop3d_loader import SEQ_NAME, make_pop3d_fixture  # noqa: E402

pytestmark = [pytest.mark.slow]


class TestPop3dTrackevalSmoke:
    """K=9 end-to-end smoke: synthetic 3D-POP fixture -> TrackEval."""

    def test_gt_txt_written_and_k9_row_format(self, tmp_path: Path) -> None:
        fixture_root = make_pop3d_fixture(tmp_path / "fixture")
        seq_name = f"{SEQ_NAME}_Cam1"

        sequences = pop3d_loader.load_sequences(fixture_root)
        assert seq_name in sequences

        benchmark_root, frame_maps = prepare_mot_directory_generic(
            tmp_path / "out",
            sequences,
            [seq_name],
            iter_frames_fn=lambda seq: pop3d_loader.iter_frames(fixture_root, seq),
            gt_writer=write_mot_gt_bbox,
        )

        gt_path = benchmark_root / "gt" / "mot_challenge" / seq_name / "gt" / "gt.txt"
        assert gt_path.exists()
        lines = gt_path.read_text().strip().split("\n")
        assert len(lines) > 0
        for line in lines:
            # Same 9-comma-field MOT row shape as the K=17 case -- the
            # writer never touches keypoint arrays, only bbox + id.
            assert len(line.split(",")) == 9

        assert seq_name in frame_maps
        assert len(frame_maps[seq_name]) == sequences[seq_name].n_frames

    def test_trackeval_ingests_k9_gt_and_tracker_output(self, tmp_path: Path) -> None:
        fixture_root = make_pop3d_fixture(tmp_path / "fixture")
        seq_name = f"{SEQ_NAME}_Cam1"

        sequences = pop3d_loader.load_sequences(fixture_root)

        benchmark_root, frame_maps = prepare_mot_directory_generic(
            tmp_path / "out",
            sequences,
            [seq_name],
            iter_frames_fn=lambda seq: pop3d_loader.iter_frames(fixture_root, seq),
            gt_writer=write_mot_gt_bbox,
        )

        tracker_result = run_oksort(
            fixture_root,
            seq_name,
            loader_module=pop3d_loader,
            n_keypoints=pop3d_loader.N_KEYPOINTS,
            det_thresh=0.1,
            n_init=1,
        )

        write_tracker_results(
            benchmark_root,
            "OKSort",
            [seq_name],
            {seq_name: tracker_result},
            frame_maps,
        )
        # write_mot_tracker is already K-agnostic; call directly too, to
        # confirm the tracker output path is exercised identically to
        # the K=17 smoke test.
        write_mot_tracker(
            benchmark_root,
            seq_name,
            "OKSort",
            tracker_result.per_frame_results,
            frame_maps[seq_name],
        )

        metrics = run_trackeval(benchmark_root, [seq_name], ["OKSort"])

        assert "OKSort" in metrics
        assert seq_name in metrics["OKSort"]
        seq_metrics = metrics["OKSort"][seq_name]
        for key in ("HOTA", "MOTA", "IDF1"):
            assert key in seq_metrics
            assert math.isfinite(seq_metrics[key])
