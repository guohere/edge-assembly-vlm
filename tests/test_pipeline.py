"""Local CPU unit & schema tests for the full Factory Video VLM pipeline.

Covers all Verification Standards in AGENTS.md across Milestones 1–6:
  1. Video clip sampling and workstation hand/object ROI cropping on dummy frames.
  2. Qwen3-VL multi-frame conversational schema alignment & BF16/max_pixels guardrails.
  3. Structured JSON parser, step-label token log-prob extraction, temporal smoothing,
     and Risk–Coverage reliability gate logic.
  4. End-to-end CPU dry-run smoke test across Milestones 1 → 5 + Colab notebook validity.

Compatible with both `pytest` and `python -m unittest`.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data.prepare_assembly_data import (
    balance_train_records,
    build_assembly_dataset,
    generate_synthetic_ikea_dataset,
    infer_canonical_step,
    load_step_descriptions,
    parse_timestamp_from_filename,
    sample_uniform_frames,
    split_video_ids,
)
from src.data.schema import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_NUM_FRAMES,
    extract_image_entries,
    format_qwen3_vl_conversation,
    parse_structured_json,
    validate_qwen3_vl_conversation,
)
from src.eval.eval_ikea_bench_official import (
    compute_leaderboard_scores,
    extract_official_answer,
    extract_video_ids_from_question,
    map_task_to_column,
    run_official_ikea_bench,
)
from src.eval.evaluate_video_vlm import compute_variant_metrics, run_evaluation
from src.eval.reliability_gate import (
    apply_confidence_gate,
    apply_temporal_majority_smoothing,
    compute_risk_coverage_curve,
    logprob_to_confidence_and_uncertainty,
    run_reliability_gate,
)
from src.eval.render_annotated_video import render_annotated_demo
from src.quant.quantize_and_bench import run_quantize_and_bench, summarize_latencies
from src.tracking.station_tracker import (
    DetectionBox,
    WorkstationTracker,
    compute_workstation_roi_box,
    crop_and_save_clip_roi,
    run_station_tracking,
    smooth_roi_boxes,
)
from src.train.finetune_qwen3_vl import Qwen3VLLoRAConfig, run_finetuning
from src.train.vlm_utils import extract_step_label_token_logprob


class TestMilestone1DataPipeline(unittest.TestCase):
    """Milestone 1: Temporal clip sampling, Qwen3-VL schema, JSON parser & splits."""

    def test_sample_uniform_frames_long_exact_and_short_segments(self) -> None:
        long_paths = [Path(f"frame_{i:02d}_t{10.0 + i * 0.5:.1f}s.jpg") for i in range(12)]
        long_ts = [parse_timestamp_from_filename(p) for p in long_paths]
        sampled, rel_ts = sample_uniform_frames(long_paths, long_ts, num_frames=8)

        self.assertEqual(len(sampled), 8)
        self.assertEqual(len(rel_ts), 8)
        self.assertEqual(sampled[0], long_paths[0])
        self.assertEqual(sampled[-1], long_paths[-1])
        self.assertEqual(rel_ts[0], 0.0)
        self.assertGreater(rel_ts[-1], 0.0)
        self.assertTrue(all(rel_ts[i] <= rel_ts[i + 1] for i in range(len(rel_ts) - 1)))

        short_paths = [Path(f"img_{i}.jpg") for i in range(3)]
        sampled_short, grid_ts = sample_uniform_frames(short_paths, None, num_frames=8)

        self.assertEqual(len(sampled_short), 8)
        self.assertEqual(len(grid_ts), 8)
        self.assertEqual(grid_ts[0], 0.0)
        self.assertAlmostEqual(grid_ts[-1], 3.5, places=2)
        self.assertEqual(sampled_short[0], short_paths[0])
        self.assertEqual(sampled_short[-1], short_paths[-1])

    def test_video_id_split_has_zero_leakage_and_is_deterministic(self) -> None:
        video_ids = [f"vid_{i:03d}" for i in range(12)]
        split_a = split_video_ids(video_ids, seed=42)
        split_b = split_video_ids(video_ids, seed=42)

        self.assertEqual(split_a, split_b)
        self.assertEqual(set(split_a.keys()), set(video_ids))

        train_vids = {v for v, s in split_a.items() if s == "train"}
        val_vids = {v for v, s in split_a.items() if s == "val"}
        test_vids = {v for v, s in split_a.items() if s == "test"}

        self.assertTrue(train_vids and val_vids and test_vids)
        self.assertTrue(train_vids.isdisjoint(val_vids))
        self.assertTrue(train_vids.isdisjoint(test_vids))
        self.assertTrue(val_vids.isdisjoint(test_vids))

    def test_qwen3_vl_conversation_alignment_and_pixel_cap(self) -> None:
        frame_paths = [Path(f"/tmp/clip/frame_{i:02d}.jpg") for i in range(DEFAULT_NUM_FRAMES)]
        timestamps = [round(i * 0.5, 1) for i in range(DEFAULT_NUM_FRAMES)]
        target = {
            "step_label": "insert_wooden_dowel",
            "phase": "subassembly",
            "hands_active": True,
            "summary": "Worker aligns and presses wooden dowel into pre-drilled side panel hole.",
        }

        messages = format_qwen3_vl_conversation(
            frame_paths=frame_paths,
            timestamps_sec=timestamps,
            target=target,
            max_pixels=DEFAULT_MAX_PIXELS,
        )

        summary = validate_qwen3_vl_conversation(
            messages=messages,
            expected_frame_paths=frame_paths,
            expected_num_frames=DEFAULT_NUM_FRAMES,
            max_pixels_limit=DEFAULT_MAX_PIXELS,
            require_assistant=True,
        )
        self.assertEqual(summary["num_image_placeholders"], DEFAULT_NUM_FRAMES)
        self.assertEqual(summary["num_timestamp_blocks"], DEFAULT_NUM_FRAMES)
        self.assertEqual(summary["parsed_target"]["step_label"], "insert_wooden_dowel")

        image_entries = extract_image_entries(messages)
        self.assertEqual(len(image_entries), len(frame_paths))
        for entry in image_entries:
            self.assertLessEqual(entry["max_pixels"], 256 * 32 * 32)

        with self.assertRaises(ValueError):
            validate_qwen3_vl_conversation(
                messages=messages,
                expected_frame_paths=list(reversed(frame_paths)),
                expected_num_frames=DEFAULT_NUM_FRAMES,
            )

        with self.assertRaises(ValueError):
            format_qwen3_vl_conversation(
                frame_paths=frame_paths,
                timestamps_sec=timestamps,
                target=target,
                max_pixels=DEFAULT_MAX_PIXELS + 1,
            )

    def test_structured_json_parser(self) -> None:
        raw_clean = json.dumps(
            {
                "step_label": "fasten_screw",
                "phase": "fastening",
                "hands_active": True,
                "summary": "Worker tightens screw into corner bracket with hex key.",
            }
        )
        parsed, valid, err = parse_structured_json(raw_clean)
        self.assertTrue(valid)
        self.assertIsNone(err)
        assert parsed is not None
        self.assertEqual(parsed["step_label"], "fasten_screw")

        fenced = "Predicted step:\n```json\n" + raw_clean + "\n```\nEnd."
        parsed_fenced, valid_fenced, err_fenced = parse_structured_json(fenced)
        self.assertTrue(valid_fenced)
        self.assertIsNone(err_fenced)
        assert parsed_fenced is not None
        self.assertEqual(parsed_fenced["phase"], "fastening")

        _, valid_missing, err_missing = parse_structured_json(
            '{"step_label": "align_panel", "phase": "subassembly"}'
        )
        self.assertFalse(valid_missing)
        self.assertIn("Missing required keys", err_missing or "")

        _, valid_type, err_type = parse_structured_json(
            '{"step_label": "align_panel", "phase": "subassembly", '
            '"hands_active": "yes", "summary": "Worker aligns side board."}'
        )
        self.assertFalse(valid_type)
        self.assertIn("boolean", err_type or "")

    def test_load_nested_dict_step_descriptions_like_ikea_bench(self) -> None:
        sample_entries = [
            {
                "product": "applaro",
                "category": "Bench",
                "step_id": 0,
                "description": {
                    "action": "Attaching a side frame panel to the main slatted bench seat structure.",
                    "tools": "No tools shown.",
                    "fasteners": "None explicitly labeled.",
                },
            },
            {
                "product": "applaro_3",
                "category": "Bench",
                "step_id": 0,
                "description": {
                    "action": "Inserting 4 vertical posts into pre-drilled holes on the bench base frame.",
                    "tools": "No tools shown.",
                    "fasteners": "4x posts labeled.",
                },
            },
            {
                "product": "stefan",
                "category": "Chair",
                "step_id": 2,
                "description": {
                    "action": "Fastening screws into the side rail with a hex key.",
                    "tools": "Allen key.",
                    "fasteners": "4x metal screws.",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "step_descriptions.json").write_text(
                json.dumps(sample_entries), encoding="utf-8"
            )
            lookup = load_step_descriptions(root)
            self.assertIn(("applaro", 0), lookup)
            self.assertIn(("applaro_3", 0), lookup)
            self.assertIn(("stefan", 2), lookup)

            lbl0, _, _, sum0 = infer_canonical_step(lookup[("applaro", 0)], 0, "applaro")
            lbl1, _, _, _ = infer_canonical_step(lookup[("applaro_3", 0)], 0, "applaro_3")
            lbl2, _, _, _ = infer_canonical_step(lookup[("stefan", 2)], 2, "stefan")

            self.assertEqual(lbl0, "align_panel")
            self.assertIn("side frame panel", sum0)
            self.assertEqual(lbl1, "attach_leg")
            self.assertEqual(lbl2, "fasten_screw")


class TestMilestone2TrackingAndCropping(unittest.TestCase):
    """Milestone 2: Workstation & hand/part ROI tracking, smoothing & cropping."""

    def test_workstation_roi_box_and_temporal_smoothing(self) -> None:
        dets = [
            DetectionBox(40, 20, 140, 210, label="worker", confidence=0.92, track_id=1),
            DetectionBox(120, 110, 160, 140, label="hand_roi", confidence=0.81, track_id=2),
            DetectionBox(150, 120, 240, 170, label="active_part", confidence=0.75, track_id=3),
        ]
        roi = compute_workstation_roi_box(dets, frame_w=320, frame_h=240)
        x1, y1, x2, y2 = roi
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 320)
        self.assertLessEqual(y2, 240)
        self.assertGreater(x2 - x1, 100)
        self.assertGreater(y2 - y1, 80)

        # Noisy jittery boxes should become strictly smoother after zero-phase EMA
        jittery = [
            (20, 30, 260, 210),
            (60, 50, 290, 225),
            (15, 25, 255, 205),
            (55, 45, 285, 220),
            (25, 35, 265, 212),
        ]
        smoothed = smooth_roi_boxes(jittery, frame_w=320, frame_h=240, alpha=0.35)
        self.assertEqual(len(smoothed), len(jittery))

        raw_diff = float(np.mean(np.abs(np.diff(np.asarray(jittery), axis=0))))
        smooth_diff = float(np.mean(np.abs(np.diff(np.asarray(smoothed), axis=0))))
        self.assertLess(smooth_diff, raw_diff)

    def test_crop_clip_frames_tracked_and_skip_tracking_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frame_paths: List[Path] = []
            for i in range(8):
                img = Image.new("RGB", (320, 240), (140, 145, 150))
                draw = ImageDraw.Draw(img)
                draw.rectangle([50 + i * 3, 40, 140 + i * 3, 180], fill=(60, 80, 120))
                draw.ellipse([135 + i * 3, 110, 170 + i * 3, 140], fill=(225, 175, 140))
                fp = tmp_path / f"frame_{i:02d}.jpg"
                img.save(fp)
                frame_paths.append(fp)

            tracker = WorkstationTracker(dry_run=True)
            cropped, meta, area_ratio = crop_and_save_clip_roi(
                frame_paths=frame_paths,
                clip_crop_dir=tmp_path / "crops",
                tracker=tracker,
                skip_tracking=False,
            )
            self.assertEqual(len(cropped), 8)
            self.assertEqual(len(meta), 8)
            self.assertGreater(area_ratio, 0.2)
            self.assertLessEqual(area_ratio, 1.0)
            for cp in cropped:
                self.assertTrue(Path(cp).exists())

            # --skip-tracking returns original full frames untouched
            raw_out, raw_meta, raw_area = crop_and_save_clip_roi(
                frame_paths=frame_paths,
                clip_crop_dir=tmp_path / "crops_skipped",
                tracker=None,
                skip_tracking=True,
            )
            self.assertEqual(raw_area, 1.0)
            self.assertEqual(len(raw_out), 8)
            self.assertEqual(raw_meta[0]["roi_box"], [0, 0, 320, 240])


class TestMilestone3To5ConfigAndReliabilityGate(unittest.TestCase):
    """Milestones 3–5: Precision guardrails, token log-prob gate & temporal smoothing."""

    def test_qwen3_vl_precision_and_pixel_guardrails(self) -> None:
        valid_cfg = Qwen3VLLoRAConfig()
        valid_cfg.validate()  # Should succeed

        with self.assertRaises(ValueError):
            Qwen3VLLoRAConfig(bf16=False, fp16=True).validate()

        with self.assertRaises(ValueError):
            Qwen3VLLoRAConfig(max_pixels=DEFAULT_MAX_PIXELS + 1024).validate()

    def test_step_label_token_logprob_extraction(self) -> None:
        tokens = ['{"', 'step_label', '": "', 'insert', '_', 'wooden', '_', 'dowel', '", "', 'phase', '": "subassembly"}']
        logprobs = [-0.01, -0.02, -0.01, -0.10, -0.05, -0.20, -0.05, -0.10, -0.02, -0.03, -0.04]
        mean_lp, conf = extract_step_label_token_logprob(tokens, logprobs)
        # Value tokens are indices 3..7 -> mean = (-0.10 - 0.05 - 0.20 - 0.05 - 0.10) / 5 = -0.10
        self.assertAlmostEqual(mean_lp, -0.10, places=4)
        self.assertAlmostEqual(conf, math.exp(-0.10), places=4)

    def test_temporal_smoothing_and_risk_coverage_gate(self) -> None:
        # Video with 1 transient wrong middle clip surrounded by high-confidence correct clips
        records = [
            {
                "clip_id": "c0",
                "video_id": "v1",
                "ground_truth": {"step_label": "fasten_screw"},
                "prediction": {"step_label": "fasten_screw"},
                "json_valid": True,
                "is_correct": True,
                "step_label_confidence": 0.95,
            },
            {
                "clip_id": "c1",
                "video_id": "v1",
                "ground_truth": {"step_label": "fasten_screw"},
                "prediction": {"step_label": "insert_wooden_dowel"},
                "json_valid": True,
                "is_correct": False,
                "step_label_confidence": 0.35,
            },
            {
                "clip_id": "c2",
                "video_id": "v1",
                "ground_truth": {"step_label": "fasten_screw"},
                "prediction": {"step_label": "fasten_screw"},
                "json_valid": True,
                "is_correct": True,
                "step_label_confidence": 0.94,
            },
            {
                "clip_id": "c3",
                "video_id": "v2",
                "ground_truth": {"step_label": "align_panel"},
                "prediction": {"step_label": "install_shelf_or_slat"},
                "json_valid": True,
                "is_correct": False,
                "step_label_confidence": 0.22,
            },
        ]
        smoothed = apply_temporal_majority_smoothing(records, window_size=3)
        # Middle clip c1 should be corrected by high-confidence neighbors c0 & c2
        self.assertEqual(smoothed[1]["smoothed_step_label"], "fasten_screw")
        self.assertTrue(smoothed[1]["smoothed_is_correct"])

        # Gating at 75% coverage should flag lowest-confidence error clip c3 and hit 100% selective accuracy!
        gated, stats = apply_confidence_gate(smoothed, target_coverage=0.75)
        self.assertEqual(gated[3]["gate_decision"], "FLAGGED_FOR_REVIEW")
        self.assertEqual(stats["gated_selective_accuracy_pct"], 100.0)
        self.assertGreater(stats["gated_selective_accuracy_pct"], stats["raw_full_coverage_accuracy_pct"])

        confs = [r["combined_confidence"] for r in smoothed]
        corr = [r["smoothed_is_correct"] for r in smoothed]
        curve = compute_risk_coverage_curve(confs, corr)
        self.assertLessEqual(curve["aurc"], 0.25)

        conf_val, unc_val = logprob_to_confidence_and_uncertainty(-0.25)
        self.assertAlmostEqual(unc_val, 0.25, places=4)
        self.assertAlmostEqual(conf_val, math.exp(-0.25), places=4)

        lat_stats = summarize_latencies([400.0, 420.0, 440.0])
        self.assertAlmostEqual(lat_stats["mean_latency_ms"], 420.0, places=2)
        self.assertGreater(lat_stats["throughput_clips_per_sec"], 2.0)


class TestEndToEndDryRunAndNotebook(unittest.TestCase):
    """Full CPU dry-run verification across Milestones 1 → 6."""

    def test_full_pipeline_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            raw_dir = out_dir / "synthetic_raw"

            # Milestone 1: Dataset build
            generate_synthetic_ikea_dataset(raw_dir=raw_dir, num_videos=6, frames_per_segment=10, seed=7)
            m1 = build_assembly_dataset(
                raw_dir=raw_dir,
                output_dir=out_dir,
                num_frames=8,
                max_pixels=DEFAULT_MAX_PIXELS,
                max_samples=12,
                seed=7,
            )
            self.assertEqual(m1["total_clips"], 12)
            self.assertEqual(len(m1["lookalike_pairs"]), 4)

            # Milestone 2: Station ROI tracking
            m2 = run_station_tracking(output_dir=out_dir, dry_run=True)
            self.assertTrue(m2["tracking_applied"])
            self.assertEqual(sum(m2["split_counts"].values()), 12)

            # Milestone 3: Qwen3-VL BF16 LoRA & 4-bit QLoRA trainer dry-runs
            m3 = run_finetuning(output_dir=out_dir, cfg=Qwen3VLLoRAConfig(), dry_run=True)
            self.assertTrue(m3["dry_run"])
            self.assertGreater(m3["total_frames_validated"], 0)
            m3_qlora = run_finetuning(
                output_dir=out_dir,
                cfg=Qwen3VLLoRAConfig(qlora=True),
                dry_run=True,
            )
            self.assertTrue(m3_qlora["qlora"])
            self.assertIsNone(m3_qlora["merged_bf16_dir"])

            # Milestone 4: Quantization & hardware benchmark dry-run (BF16, INT8, Merge-NF4, QLoRA-INT4)
            m4 = run_quantize_and_bench(
                output_dir=out_dir,
                max_samples=6,
                include_int8=True,
                include_qlora=True,
                dry_run=True,
            )
            for expected_var in ("zero_shot_bf16", "finetuned_bf16", "finetuned_int8", "finetuned_int4", "qlora_int4"):
                self.assertIn(expected_var, m4["variants"])
            self.assertLess(
                m4["variants"]["qlora_int4"]["peak_vram_gb"],
                m4["variants"]["finetuned_bf16"]["peak_vram_gb"],
            )

            # Milestone 5A: Evaluation across all 5 variants + 5-panel Confusion Matrix + Benchmark Table
            m5a = run_evaluation(
                output_dir=out_dir,
                max_samples=12,
                variants=("zero_shot_bf16", "finetuned_bf16", "finetuned_int8", "finetuned_int4", "qlora_int4"),
                dry_run=True,
            )
            self.assertTrue(Path(m5a["benchmark_table_path"]).exists())
            self.assertTrue(Path(m5a["confusion_matrix_path"]).exists())

            # Milestone 5B: Production reliability gate + base-rate lift metrics + Risk-Coverage plot
            m5b = run_reliability_gate(output_dir=out_dir, variant="qlora_int4", dry_run=True)
            self.assertTrue(Path(m5b["risk_coverage_plot_path"]).exists())
            self.assertTrue(Path(m5b["gated_predictions_path"]).exists())
            self.assertIn("base_error_rate_pct", m5b["gate_stats"])
            self.assertIn("error_catch_lift_over_random", m5b["gate_stats"])

            # Milestone 5C: Annotated side-by-side MP4 & GIF demo
            m5c = render_annotated_demo(output_dir=out_dir, max_clips=4, dry_run=True)
            self.assertTrue(Path(m5c["gif_path"]).exists())
            self.assertTrue(Path(m5c["mp4_path"]).exists())
            self.assertGreater(Path(m5c["gif_path"]).stat().st_size, 1000)

    def test_colab_notebook_structure_is_valid(self) -> None:
        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        nb_files = sorted(nb_dir.glob("*.ipynb"))
        self.assertTrue(nb_files, f"Expected a Colab notebook under {nb_dir}")
        nb = json.loads(nb_files[0].read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

    def test_train_class_balancing_and_official_ikea_bench_eval(self) -> None:
        # 1) Verify class balancing upsamples minority class and preserves source_clip_id
        imbalanced = [
            {"clip_id": f"maj_{i}", "target": {"step_label": "fasten_screw"}} for i in range(8)
        ] + [
            {"clip_id": f"min_{i}", "target": {"step_label": "insert_wooden_dowel"}} for i in range(2)
        ]
        balanced = balance_train_records(imbalanced, seed=42, max_oversample_factor=4)
        counts = {}
        for r in balanced:
            lbl = r["target"]["step_label"]
            counts[lbl] = counts.get(lbl, 0) + 1
            self.assertIn("source_clip_id", r)
        self.assertEqual(counts["fasten_screw"], 8)
        self.assertEqual(counts["insert_wooden_dowel"], 8)

        # 2) Verify official IKEA-Bench task mapping, answer parsing, video-ID extraction & dry-run
        self.assertEqual(map_task_to_column("1a"), "T1")
        self.assertEqual(map_task_to_column("1b"), "T2")
        self.assertEqual(map_task_to_column("2a"), "T3")
        self.assertEqual(map_task_to_column("2b"), "T4")
        self.assertEqual(map_task_to_column("1c"), "D1")
        self.assertEqual(map_task_to_column("2c"), "D2")

        self.assertEqual(extract_official_answer("The correct option is B.", "1a"), "B")
        self.assertEqual(extract_official_answer("Yes, the video matches the diagram.", "1b"), "Yes")
        self.assertEqual(extract_official_answer("Answer: No", "1c"), "No")

        sample_q = {
            "id": "q1",
            "video_frames": ["qa_frames/Bench/tjusig/step3/MNGqJ4gXqbA/frame_00_t12.0s.jpg"],
        }
        self.assertEqual(extract_video_ids_from_question(sample_q), {"MNGqJ4gXqbA"})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            report = run_official_ikea_bench(
                output_dir=out_dir,
                variants=("zero_shot_bf16",),
                scope="full",
                dry_run=True,
            )
            md_path = Path(report["leaderboard_md_path"])
            self.assertTrue(md_path.exists())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| Model | Params | T1 | T2 | T3 | T4 | D1 | D2 | Avg |", md_text)
            self.assertIn("Qwen3-VL-8B (Official)", md_text)
            self.assertIn("Random baseline", md_text)


if __name__ == "__main__":
    unittest.main()
