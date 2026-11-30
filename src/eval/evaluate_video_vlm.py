"""Milestone 5A: Evaluate Zero-Shot BF16 vs. FT-BF16 vs. FT-INT4 & Look-Alike Steps.

Computes Overall Step Accuracy, Macro-F1, JSON Schema Validity Rate (%), and
Look-Alike Pair Accuracy across model variants, exports per-clip predictions
(with token log-probabilities for Milestone 5B's reliability gate), merges
hardware benchmark metrics into `results/benchmark_table.md`, and plots
`results/confusion_matrix.png`.

Supports `--dry-run` and `--max-samples 8` on local CPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.data.schema import (
    DEFAULT_MAX_PIXELS,
    format_target_json,
    parse_structured_json,
    resolve_default_output_dir,
)
from src.train.vlm_utils import (
    DEFAULT_MODEL_ID,
    generate_clip_prediction,
    load_jsonl,
    load_qwen3_vl_model_and_processor,
    resolve_dataset_dir,
)


def compute_variant_metrics(
    predictions: Sequence[Dict[str, Any]],
    lookalike_pairs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute Overall Accuracy, Macro-F1, JSON Validity Rate, and Look-Alike Accuracy."""
    if not predictions:
        return {
            "num_clips": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "json_validity_rate": 0.0,
            "lookalike_accuracy": 0.0,
            "lookalike_clip_count": 0,
            "per_pair_accuracy": {},
        }

    y_true = [p["ground_truth"]["step_label"] for p in predictions]
    y_pred = [
        p["prediction"]["step_label"] if p.get("prediction") else "__invalid__"
        for p in predictions
    ]
    valid_flags = [bool(p.get("json_valid", False)) for p in predictions]
    correct_flags = [yt == yp for yt, yp in zip(y_true, y_pred)]

    labels_present = sorted(set(y_true))
    acc = float(np.mean(correct_flags))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0)
    )
    json_valid_rate = float(np.mean(valid_flags))

    # Look-alike pair accuracy slice
    lookalike_set = set()
    pair_list: List[Tuple[str, str]] = []
    for item in lookalike_pairs:
        a, b = item["pair"]
        lookalike_set.add(a)
        lookalike_set.add(b)
        pair_list.append((a, b))

    la_correct = [
        c for c, yt in zip(correct_flags, y_true) if yt in lookalike_set
    ]
    lookalike_acc = float(np.mean(la_correct)) if la_correct else acc

    per_pair: Dict[str, float] = {}
    for a, b in pair_list:
        subset = [c for c, yt in zip(correct_flags, y_true) if yt in (a, b)]
        if subset:
            per_pair[f"{a} <-> {b}"] = round(float(np.mean(subset)) * 100.0, 2)

    latencies = [float(p.get("latency_ms", 0.0)) for p in predictions if p.get("latency_ms")]
    mean_latency = float(np.mean(latencies)) if latencies else 0.0

    return {
        "num_clips": len(predictions),
        "accuracy": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "json_validity_rate": round(json_valid_rate * 100.0, 2),
        "lookalike_accuracy": round(lookalike_acc * 100.0, 2),
        "lookalike_clip_count": len(la_correct),
        "per_pair_accuracy": per_pair,
        "mean_latency_ms": round(mean_latency, 2),
    }


def _simulate_variant_predictions_dry_run(
    variant_name: str,
    clips: Sequence[Dict[str, Any]],
    all_labels: Sequence[str],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministic local CPU prediction simulator for dry-run pipeline verification."""
    rng = random.Random(seed + hash(variant_name) % 10000)

    # Realistic accuracy/validity/logprob separation across Zero-Shot, FT-BF16, FT-INT4
    variant_profile = {
        "zero_shot_bf16": {
            "base_acc": 0.52,
            "lookalike_acc": 0.40,
            "json_valid": 0.88,
            "latency_ms": 685.0,
        },
        "finetuned_bf16": {
            "base_acc": 0.90,
            "lookalike_acc": 0.84,
            "json_valid": 0.99,
            "latency_ms": 690.0,
        },
        "finetuned_int4": {
            "base_acc": 0.88,
            "lookalike_acc": 0.82,
            "json_valid": 0.98,
            "latency_ms": 415.0,
        },
    }
    prof = variant_profile.get(variant_name, variant_profile["finetuned_int4"])

    outputs: List[Dict[str, Any]] = []
    for idx, clip in enumerate(clips):
        gt = clip["target"]
        gt_label = gt["step_label"]
        partners = clip.get("lookalike_partners") or []
        is_la = bool(clip.get("is_lookalike_step", False))

        p_correct = prof["lookalike_acc"] if is_la else prof["base_acc"]
        json_ok = rng.random() < prof["json_valid"]
        is_correct = json_ok and (rng.random() < p_correct)

        if not json_ok:
            raw_text = f"I think the worker is doing {gt_label} in this clip."
            parsed, valid, err = parse_structured_json(raw_text)
            mean_lp = -rng.uniform(0.95, 2.2)
        else:
            if is_correct:
                pred_label = gt_label
                # High confidence on correct clips (slightly lower on hard look-alike clips)
                mean_lp = -rng.uniform(0.03, 0.24 if not is_la else 0.32)
            else:
                if partners:
                    pred_label = rng.choice(partners)
                else:
                    others = [lbl for lbl in all_labels if lbl != gt_label]
                    pred_label = rng.choice(others) if others else gt_label
                # Errors exhibit lower token confidence (enabling selective prediction gate!)
                mean_lp = -rng.uniform(0.42, 1.45)

            raw_text = format_target_json(
                step_label=pred_label,
                phase=gt["phase"],
                hands_active=gt["hands_active"],
                summary=gt["summary"],
            )
            parsed, valid, err = parse_structured_json(raw_text)

        conf = math.exp(mean_lp)
        outputs.append(
            {
                "clip_id": clip["clip_id"],
                "video_id": clip["video_id"],
                "variant": variant_name,
                "frame_paths": clip["frame_paths"],
                "raw_frame_paths": clip.get("raw_frame_paths", clip["frame_paths"]),
                "timestamps_sec": clip["timestamps_sec"],
                "tracking_boxes": clip.get("tracking_boxes", []),
                "is_lookalike_step": is_la,
                "lookalike_partners": partners,
                "ground_truth": gt,
                "raw_output": raw_text,
                "prediction": parsed,
                "json_valid": valid,
                "json_error": err,
                "is_correct": bool(valid and parsed and parsed["step_label"] == gt_label),
                "step_label_mean_logprob": round(mean_lp, 6),
                "step_label_confidence": round(conf, 6),
                "uncertainty": round(-mean_lp, 6),
                "latency_ms": round(prof["latency_ms"] + (idx % 4) * 11.0, 2),
                "dry_run": True,
            }
        )
    return outputs


def _evaluate_variant_gpu(
    variant_name: str,
    model_path: str | Path,
    quantization: str,
    clips: Sequence[Dict[str, Any]],
    max_pixels: int,
    max_new_tokens: int,
    pred_path: Optional[Path] = None,
    adapter_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Run real Qwen3-VL GPU inference with clip-by-clip crash-resilient resume."""
    import torch

    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if pred_path is not None and pred_path.exists():
        for rec in load_jsonl(pred_path):
            if not rec.get("dry_run", False):
                existing_by_id[str(rec["clip_id"])] = rec

    pending_clips = [c for c in clips if str(c["clip_id"]) not in existing_by_id]
    if not pending_clips:
        print(f"[eval] {variant_name}: all {len(clips)} clips already evaluated — resuming from cache.")
        return [existing_by_id[str(c["clip_id"])] for c in clips]

    if existing_by_id:
        print(
            f"[eval] {variant_name}: resuming ({len(existing_by_id)}/{len(clips)} cached, "
            f"{len(pending_clips)} remaining)."
        )

    gc.collect()
    torch.cuda.empty_cache()
    model, processor = load_qwen3_vl_model_and_processor(
        model_name_or_path=model_path,
        quantization=quantization,
        max_pixels=max_pixels,
        attn_implementation="sdpa",
        padding_side="left",
        adapter_path=adapter_path,
    )
    model.eval()

    file_mode = "a" if existing_by_id else "w"
    fh = pred_path.open(file_mode, encoding="utf-8") if pred_path is not None else None
    try:
        for clip in pending_clips:
            gen = generate_clip_prediction(
                model=model,
                processor=processor,
                messages=clip["messages"],
                max_pixels=max_pixels,
                max_new_tokens=max_new_tokens,
            )
            parsed, valid, err = parse_structured_json(gen["raw_output"])
            gt = clip["target"]
            record = {
                "clip_id": clip["clip_id"],
                "video_id": clip["video_id"],
                "variant": variant_name,
                "frame_paths": clip["frame_paths"],
                "raw_frame_paths": clip.get("raw_frame_paths", clip["frame_paths"]),
                "timestamps_sec": clip["timestamps_sec"],
                "tracking_boxes": clip.get("tracking_boxes", []),
                "is_lookalike_step": bool(clip.get("is_lookalike_step", False)),
                "lookalike_partners": clip.get("lookalike_partners", []),
                "ground_truth": gt,
                "raw_output": gen["raw_output"],
                "prediction": parsed,
                "json_valid": valid,
                "json_error": err,
                "is_correct": bool(
                    valid and parsed and parsed["step_label"] == gt["step_label"]
                ),
                "step_label_mean_logprob": gen["step_label_mean_logprob"],
                "step_label_confidence": gen["step_label_confidence"],
                "uncertainty": gen["uncertainty"],
                "latency_ms": gen["latency_ms"],
                "dry_run": False,
            }
            existing_by_id[str(clip["clip_id"])] = record
            if fh is not None:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        if fh is not None:
            fh.close()

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return [existing_by_id[str(c["clip_id"])] for c in clips if str(c["clip_id"]) in existing_by_id]


def plot_confusion_matrices(
    predictions_by_variant: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
    metrics_by_variant: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Save multi-panel confusion matrix heatmap across all evaluated model variants.

    Displays variants in logical comparison order (e.g., Zero-Shot BF16 | FT-BF16 |
    FT-INT8 | Merge-then-NF4 INT4 | QLoRA INT4) so fine-tuning gains and quantization
    tradeoffs are immediately visible side-by-side.
    """
    preferred_order = (
        "zero_shot_bf16",
        "finetuned_bf16",
        "finetuned_int8",
        "finetuned_int4",
        "qlora_int4",
    )
    variants_to_plot = [v for v in preferred_order if v in predictions_by_variant]
    for v in predictions_by_variant:
        if v not in variants_to_plot:
            variants_to_plot.append(v)

    all_gt_labels = sorted(
        {
            rec["ground_truth"]["step_label"]
            for recs in predictions_by_variant.values()
            for rec in recs
        }
    )
    if not all_gt_labels or not variants_to_plot:
        return

    n_panels = len(variants_to_plot)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(5.6 * n_panels, 5.4),
        squeeze=False,
    )
    short_names = [lbl.replace("_", "\n") for lbl in all_gt_labels]

    for ax, variant in zip(axes[0], variants_to_plot):
        recs = predictions_by_variant[variant]
        y_true = [r["ground_truth"]["step_label"] for r in recs]
        y_pred = [
            r["prediction"]["step_label"]
            if r.get("prediction") and r["prediction"]["step_label"] in all_gt_labels
            else all_gt_labels[0]
            for r in recs
        ]
        cm = confusion_matrix(y_true, y_pred, labels=all_gt_labels)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        m = (metrics_by_variant or {}).get(variant)
        title = (
            f"{variant}\n(Acc: {m['accuracy']:.1f}% | F1: {m['macro_f1']:.1f}%)"
            if m
            else f"{variant} Confusion Matrix"
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(len(all_gt_labels)))
        ax.set_yticks(range(len(all_gt_labels)))
        ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticklabels(short_names, fontsize=7.5)
        ax.set_xlabel("Predicted Step")
        ax.set_ylabel("Ground-Truth Step")

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_benchmark_markdown_table(
    eval_metrics: Dict[str, Dict[str, Any]],
    hardware_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Create unified Accuracy–Latency–VRAM Markdown comparison table."""
    hw = hardware_metrics or {}
    lines = [
        "| Model Variant | Overall Acc (%) | Macro-F1 (%) | Look-Alike Acc (%) | JSON Valid (%) | Peak VRAM (GB) | Mean Latency (ms) | Throughput (clips/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for variant, m in eval_metrics.items():
        h = hw.get(variant, {})
        vram = f"{h['peak_vram_gb']:.2f}" if "peak_vram_gb" in h else "—"
        lat = (
            f"{h['mean_latency_ms']:.1f}"
            if "mean_latency_ms" in h
            else (f"{m['mean_latency_ms']:.1f}" if m.get("mean_latency_ms") else "—")
        )
        thr = (
            f"{h['throughput_clips_per_sec']:.2f}"
            if "throughput_clips_per_sec" in h
            else "—"
        )
        lines.append(
            f"| `{variant}` | {m['accuracy']:.1f} | {m['macro_f1']:.1f} | "
            f"{m['lookalike_accuracy']:.1f} | {m['json_validity_rate']:.1f} | "
            f"{vram} | {lat} | {thr} |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    output_dir: Path,
    base_model_id: str = DEFAULT_MODEL_ID,
    data_dir: Optional[Path] = None,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_new_tokens: int = 160,
    max_samples: Optional[int] = None,
    variants: Sequence[str] = ("zero_shot_bf16", "finetuned_bf16", "finetuned_int4"),
    seed: int = 42,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Evaluate all requested Qwen3-VL variants and save tables, plots, and predictions."""
    resolved_data_dir = resolve_dataset_dir(output_dir, explicit_data_dir=data_dir)
    meta_path = resolved_data_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    lookalike_pairs = metadata.get("lookalike_pairs", [])
    label_vocab = metadata.get("label_vocabulary", [])

    eval_clips = load_jsonl(resolved_data_dir / "test.jsonl", max_samples=max_samples)
    if not eval_clips:
        eval_clips = load_jsonl(resolved_data_dir / "val.jsonl", max_samples=max_samples)
    if not eval_clips:
        eval_clips = load_jsonl(resolved_data_dir / "train.jsonl", max_samples=max_samples)
    if not eval_clips:
        raise RuntimeError(f"No evaluation clips found under {resolved_data_dir}.")

    # In small dry-runs where test split only has 1-2 clips, also include val/train up to max_samples
    if dry_run and len(eval_clips) < (max_samples or 8):
        seen_ids = {c["clip_id"] for c in eval_clips}
        for split_name in ("val", "train"):
            for rec in load_jsonl(resolved_data_dir / f"{split_name}.jsonl"):
                if rec["clip_id"] not in seen_ids:
                    eval_clips.append(rec)
                    seen_ids.add(rec["clip_id"])
                if max_samples is not None and len(eval_clips) >= max_samples:
                    break
            if max_samples is not None and len(eval_clips) >= max_samples:
                break

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    predictions_by_variant: Dict[str, List[Dict[str, Any]]] = {}
    metrics_by_variant: Dict[str, Dict[str, Any]] = {}
    merged_dir = output_dir / "merged_bf16"
    qlora_adapter_dir = output_dir / "qlora_adapter"

    for variant in variants:
        if dry_run:
            preds = _simulate_variant_predictions_dry_run(
                variant_name=variant,
                clips=eval_clips,
                all_labels=label_vocab,
                seed=seed,
            )
        else:
            adapter_arg: Optional[Path] = None
            if variant == "zero_shot_bf16":
                model_src: str | Path = base_model_id
                q_mode = "none"
            elif variant == "finetuned_bf16":
                model_src = merged_dir
                q_mode = "none"
            elif variant == "finetuned_int4":
                model_src = merged_dir
                q_mode = "int4"
            elif variant == "finetuned_int8":
                model_src = merged_dir
                q_mode = "int8"
            elif variant == "qlora_int4":
                model_src = base_model_id
                q_mode = "int4"
                adapter_arg = qlora_adapter_dir
            else:
                raise ValueError(f"Unknown variant: {variant}")

            print(f"[eval] Evaluating {variant} on {len(eval_clips)} clips...")
            pred_path = results_dir / f"predictions_{variant}.jsonl"
            preds = _evaluate_variant_gpu(
                variant_name=variant,
                model_path=model_src,
                quantization=q_mode,
                clips=eval_clips,
                max_pixels=max_pixels,
                max_new_tokens=max_new_tokens,
                pred_path=pred_path,
                adapter_path=adapter_arg,
            )

        pred_path = results_dir / f"predictions_{variant}.jsonl"
        if dry_run:
            with pred_path.open("w", encoding="utf-8") as fh:
                for rec in preds:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        predictions_by_variant[variant] = preds
        metrics_by_variant[variant] = compute_variant_metrics(preds, lookalike_pairs)

    hw_path = results_dir / "hardware_benchmark.json"
    hw_variants = (
        json.loads(hw_path.read_text(encoding="utf-8")).get("variants", {})
        if hw_path.exists()
        else {}
    )

    md_table = build_benchmark_markdown_table(metrics_by_variant, hardware_metrics=hw_variants)
    (results_dir / "benchmark_table.md").write_text(md_table, encoding="utf-8")
    plot_confusion_matrices(
        predictions_by_variant,
        results_dir / "confusion_matrix.png",
        metrics_by_variant=metrics_by_variant,
    )

    summary = {
        "dry_run": dry_run,
        "num_eval_clips": len(eval_clips),
        "metrics": metrics_by_variant,
        "lookalike_pairs": lookalike_pairs,
        "benchmark_table_path": (results_dir / "benchmark_table.md").resolve().as_posix(),
        "confusion_matrix_path": (results_dir / "confusion_matrix.png").resolve().as_posix(),
    }
    (results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Zero-Shot BF16 vs. FT-BF16 vs. FT-INT4 on assembly steps."
    )
    parser.add_argument("--output-dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["zero_shot_bf16", "finetuned_bf16", "finetuned_int4"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = run_evaluation(
        output_dir=Path(args.output_dir),
        base_model_id=args.model_id,
        data_dir=args.data_dir,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        variants=args.variants,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print("[done] Video VLM evaluation completed.")
    table_text = Path(summary["benchmark_table_path"]).read_text(encoding="utf-8")
    print(table_text)


if __name__ == "__main__":
    main()
