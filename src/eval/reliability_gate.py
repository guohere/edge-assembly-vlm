"""Milestone 5B: Production Reliability Gate (Logprob Uncertainty + Temporal Smoothing).

Extracts mean token log-probability over predicted `step_label` tokens as an
uncertainty score u(x) = -mean_logprob, applies confidence-weighted temporal
sliding-window smoothing across consecutive clips of each assembly video, computes
the Risk–Coverage curve (`results/risk_coverage.png`), and flags low-confidence /
ambiguous clips for human review (`results/gated_predictions.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.schema import resolve_default_output_dir
from src.train.vlm_utils import load_jsonl


def logprob_to_confidence_and_uncertainty(mean_logprob: float) -> Tuple[float, float]:
    """Convert mean token log-probability (<= 0) to (confidence in [0,1], uncertainty >= 0)."""
    clamped_lp = min(0.0, float(mean_logprob))
    confidence = float(math.exp(clamped_lp))
    uncertainty = float(-clamped_lp)
    return round(confidence, 6), round(uncertainty, 6)


def apply_temporal_majority_smoothing(
    records: Sequence[Dict[str, Any]],
    window_size: int = 3,
) -> List[Dict[str, Any]]:
    """Apply confidence-weighted sliding-window majority smoothing per `video_id`.

    Preserves input order while smoothing transient single-clip misclassifications
    across adjacent clips of the same assembly video.
    """
    if window_size <= 1 or not records:
        out: List[Dict[str, Any]] = []
        for rec in records:
            copy = dict(rec)
            pred_label = (
                rec["prediction"]["step_label"]
                if rec.get("prediction")
                else "__invalid__"
            )
            copy["smoothed_step_label"] = pred_label
            copy["temporal_consistency"] = 1.0
            copy["smoothed_is_correct"] = (
                pred_label == rec["ground_truth"]["step_label"]
            )
            out.append(copy)
        return out

    half = window_size // 2
    by_video_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_video_indices[str(rec.get("video_id", "default"))].append(idx)

    smoothed_records: List[Optional[Dict[str, Any]]] = [None] * len(records)

    for vid_indices in by_video_indices.values():
        n = len(vid_indices)
        for pos, orig_idx in enumerate(vid_indices):
            center_rec = records[orig_idx]
            center_lbl = (
                center_rec["prediction"]["step_label"]
                if center_rec.get("prediction")
                else "__invalid__"
            )
            center_conf = float(center_rec.get("step_label_confidence", 0.5))

            lo = max(0, pos - half)
            hi = min(n, pos + half + 1)
            window_recs = [records[vid_indices[k]] for k in range(lo, hi)]

            # Only override a center clip when flanking neighbors agree on a single label
            # (classic A -> B_glitch -> A transient error) and out-vote the center clip.
            best_label = center_lbl
            neighbor_agree = False
            if pos > 0 and pos < n - 1:
                left_rec = records[vid_indices[pos - 1]]
                right_rec = records[vid_indices[pos + 1]]
                left_lbl = (
                    left_rec["prediction"]["step_label"]
                    if left_rec.get("prediction")
                    else "__invalid__"
                )
                right_lbl = (
                    right_rec["prediction"]["step_label"]
                    if right_rec.get("prediction")
                    else "__invalid__"
                )
                left_conf = float(left_rec.get("step_label_confidence", 0.5))
                right_conf = float(right_rec.get("step_label_confidence", 0.5))
                if (
                    left_lbl == right_lbl
                    and left_lbl != "__invalid__"
                    and left_lbl != center_lbl
                    and (0.5 * (left_conf + right_conf)) > center_conf
                ):
                    best_label = left_lbl
                    neighbor_agree = True

            matching_weight = 0.0
            total_weight = 0.0
            for w_rec in window_recs:
                lbl = (
                    w_rec["prediction"]["step_label"]
                    if w_rec.get("prediction")
                    else "__invalid__"
                )
                w_conf = max(1e-4, float(w_rec.get("step_label_confidence", 0.5)))
                total_weight += w_conf
                if lbl == best_label:
                    matching_weight += w_conf

            consistency = matching_weight / max(1e-8, total_weight)

            rec_copy = dict(center_rec)
            rec_copy["smoothed_step_label"] = best_label
            rec_copy["temporal_consistency"] = round(float(consistency), 4)
            rec_copy["smoothed_is_correct"] = (
                best_label == rec_copy["ground_truth"]["step_label"]
            )
            # Use token confidence as primary gate signal; boost slightly when neighbors confirm
            effective_conf = (
                min(0.99, 0.5 * (left_conf + right_conf))
                if neighbor_agree
                else center_conf
            )
            rec_copy["combined_confidence"] = round(
                min(1.0, effective_conf * (0.95 + 0.05 * float(consistency))), 6
            )
            smoothed_records[orig_idx] = rec_copy

    return [r for r in smoothed_records if r is not None]


def compute_risk_coverage_curve(
    confidences: Sequence[float],
    correct_flags: Sequence[bool],
    coverage_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute Selective Risk & Accuracy across coverage levels and AURC."""
    if not confidences or len(confidences) != len(correct_flags):
        raise ValueError("confidences and correct_flags must be non-empty and equal length.")

    n = len(confidences)
    order = np.argsort(-np.asarray(confidences, dtype=np.float64))
    sorted_conf = np.asarray(confidences, dtype=np.float64)[order]
    sorted_corr = np.asarray(correct_flags, dtype=np.float64)[order]

    grid = (
        list(coverage_grid)
        if coverage_grid is not None
        else [round(c, 2) for c in np.linspace(0.50, 1.00, 11)]
    )

    points: List[Dict[str, float]] = []
    for cov in grid:
        k = max(1, min(n, int(math.ceil(cov * n))))
        sel_acc = float(np.mean(sorted_corr[:k]))
        sel_risk = 1.0 - sel_acc
        threshold = float(sorted_conf[k - 1])
        points.append(
            {
                "coverage": round(k / float(n), 4),
                "target_coverage": round(float(cov), 4),
                "accepted_clips": k,
                "selective_accuracy": round(sel_acc * 100.0, 2),
                "selective_risk": round(sel_risk * 100.0, 2),
                "confidence_threshold": round(threshold, 4),
            }
        )

    # Exact Area Under Risk-Coverage Curve (AURC) over k = 1..n
    cum_correct = np.cumsum(sorted_corr)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = 1.0 - (cum_correct / ks)
    aurc = float(np.mean(risks))

    return {
        "num_clips": n,
        "full_coverage_accuracy": round(float(np.mean(sorted_corr)) * 100.0, 2),
        "aurc": round(aurc, 4),
        "curve": points,
    }


def apply_confidence_gate(
    records: Sequence[Dict[str, Any]],
    target_coverage: float = 0.85,
    min_confidence: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply selective prediction gate, routing uncertain clips to `FLAGGED_FOR_REVIEW`."""
    if not records:
        return [], {"threshold": 0.0, "coverage": 0.0, "selective_accuracy": 0.0}

    scores = [
        float(r.get("combined_confidence", r.get("step_label_confidence", 0.0)))
        for r in records
    ]

    if min_confidence is not None:
        threshold = float(min_confidence)
    else:
        n = len(scores)
        k = max(1, min(n, int(math.ceil(target_coverage * n))))
        sorted_scores = sorted(scores, reverse=True)
        threshold = float(sorted_scores[k - 1])

    gated: List[Dict[str, Any]] = []
    accepted_correct = 0
    accepted_total = 0
    flagged_total = 0
    flagged_errors_caught = 0

    for rec, score in zip(records, scores):
        is_correct = bool(rec.get("smoothed_is_correct", rec.get("is_correct", False)))
        passed = bool(rec.get("json_valid", True)) and (score >= threshold)
        decision = "PASS" if passed else "FLAGGED_FOR_REVIEW"

        if passed:
            accepted_total += 1
            if is_correct:
                accepted_correct += 1
        else:
            flagged_total += 1
            if not is_correct:
                flagged_errors_caught += 1

        entry = dict(rec)
        entry["gate_score"] = round(score, 4)
        entry["gate_threshold"] = round(threshold, 4)
        entry["gate_decision"] = decision
        gated.append(entry)

    n_total = len(records)
    raw_acc = float(
        np.mean([bool(r.get("is_correct", False)) for r in records])
    ) * 100.0
    smoothed_acc = float(
        np.mean([bool(r.get("smoothed_is_correct", r.get("is_correct", False))) for r in records])
    ) * 100.0
    sel_acc = (accepted_correct / float(accepted_total) * 100.0) if accepted_total > 0 else 0.0
    actual_cov = (accepted_total / float(n_total) * 100.0) if n_total > 0 else 0.0
    base_error_rate = 100.0 - smoothed_acc
    flagged_err_prec = (
        (flagged_errors_caught / float(flagged_total) * 100.0) if flagged_total > 0 else 0.0
    )
    lift_over_random = (
        (flagged_err_prec / base_error_rate) if base_error_rate > 1e-6 else 1.0
    )

    stats = {
        "threshold": round(threshold, 4),
        "target_coverage_pct": round(target_coverage * 100.0, 2),
        "actual_coverage_pct": round(actual_cov, 2),
        "accepted_clips": accepted_total,
        "flagged_clips": flagged_total,
        "flagged_errors_caught": flagged_errors_caught,
        "base_error_rate_pct": round(base_error_rate, 2),
        "flagged_error_precision_pct": round(flagged_err_prec, 2),
        "error_catch_lift_over_random": round(lift_over_random, 2),
        "raw_full_coverage_accuracy_pct": round(raw_acc, 2),
        "smoothed_full_coverage_accuracy_pct": round(smoothed_acc, 2),
        "gated_selective_accuracy_pct": round(sel_acc, 2),
        "accuracy_gain_pct": round(sel_acc - raw_acc, 2),
    }
    return gated, stats


def plot_risk_coverage_curve(
    curve_report: Dict[str, Any],
    gate_stats: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot Risk–Coverage & Selective Accuracy figure for production reliability analysis."""
    points = curve_report["curve"]
    coverages = [p["coverage"] * 100.0 for p in points]
    risks = [p["selective_risk"] for p in points]
    accs = [p["selective_accuracy"] for p in points]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: Selective Risk vs Coverage
    ax1.plot(coverages, risks, marker="o", linewidth=2.2, color="#d9534f", label="Selective Error Rate")
    ax1.axvline(
        gate_stats["actual_coverage_pct"],
        linestyle="--",
        color="#2c3e50",
        label=f"Operating Point ({gate_stats['actual_coverage_pct']:.0f}% cov)",
    )
    ax1.set_title(f"Risk–Coverage Curve (AURC = {curve_report['aurc']:.3f})", fontweight="bold")
    ax1.set_xlabel("Automated Coverage (%)")
    ax1.set_ylabel("Selective Error Risk (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Right: Selective Accuracy vs Coverage
    ax2.plot(coverages, accs, marker="s", linewidth=2.2, color="#2e7d32", label="Selective Accuracy")
    ax2.axhline(
        gate_stats["raw_full_coverage_accuracy_pct"],
        linestyle=":",
        color="#7f8c8d",
        label=f"Ungated Baseline ({gate_stats['raw_full_coverage_accuracy_pct']:.1f}%)",
    )
    ax2.axvline(
        gate_stats["actual_coverage_pct"],
        linestyle="--",
        color="#2c3e50",
        label=f"Gated Acc ({gate_stats['gated_selective_accuracy_pct']:.1f}%)",
    )
    ax2.set_title("Production Accuracy vs. Automation Coverage", fontweight="bold")
    ax2.set_xlabel("Automated Coverage (%)")
    ax2.set_ylabel("Automated Step Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_reliability_gate(
    output_dir: Path,
    variant: str = "finetuned_int4",
    predictions_path: Optional[Path] = None,
    window_size: int = 3,
    target_coverage: float = 0.85,
    min_confidence: Optional[float] = None,
    max_samples: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run temporal smoothing, selective prediction gating, and Risk–Coverage plotting."""
    results_dir = output_dir / "results"
    pred_file = (
        predictions_path
        if predictions_path is not None
        else results_dir / f"predictions_{variant}.jsonl"
    )
    if not pred_file.exists():
        raise FileNotFoundError(
            f"Predictions file not found at {pred_file}. Run evaluate_video_vlm.py first."
        )

    records = load_jsonl(pred_file, max_samples=max_samples)
    if not records:
        raise RuntimeError(f"Predictions file {pred_file} is empty.")

    smoothed = apply_temporal_majority_smoothing(records, window_size=window_size)
    confidences = [
        float(r.get("combined_confidence", r.get("step_label_confidence", 0.0)))
        for r in smoothed
    ]
    correct_flags = [bool(r.get("smoothed_is_correct", r.get("is_correct", False))) for r in smoothed]

    curve_report = compute_risk_coverage_curve(confidences, correct_flags)
    gated_records, gate_stats = apply_confidence_gate(
        smoothed,
        target_coverage=target_coverage,
        min_confidence=min_confidence,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    gated_path = results_dir / "gated_predictions.jsonl"
    with gated_path.open("w", encoding="utf-8") as fh:
        for rec in gated_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    plot_path = results_dir / "risk_coverage.png"
    plot_risk_coverage_curve(curve_report, gate_stats, plot_path)

    report = {
        "dry_run": dry_run,
        "variant": variant,
        "window_size": window_size,
        "gate_stats": gate_stats,
        "risk_coverage": curve_report,
        "gated_predictions_path": gated_path.resolve().as_posix(),
        "risk_coverage_plot_path": plot_path.resolve().as_posix(),
    }
    (results_dir / "reliability_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run log-prob reliability gate, temporal smoothing, and Risk–Coverage curve."
    )
    parser.add_argument("--output-dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--variant", type=str, default="finetuned_int4")
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--target-coverage", type=float, default=0.85)
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = run_reliability_gate(
        output_dir=Path(args.output_dir),
        variant=args.variant,
        predictions_path=args.predictions_path,
        window_size=args.window_size,
        target_coverage=args.target_coverage,
        min_confidence=args.min_confidence,
        max_samples=args.max_samples,
        dry_run=args.dry_run,
    )
    gs = report["gate_stats"]
    aurc = report["risk_coverage"]["aurc"]
    print("[done] Production reliability gate completed.")
    print(f"  Variant            : {report['variant']}")
    print(f"  Raw Full Acc       : {gs['raw_full_coverage_accuracy_pct']:.1f}% (base error rate: {gs['base_error_rate_pct']:.1f}%)")
    print(
        f"  Gated Selective Acc: {gs['gated_selective_accuracy_pct']:.1f}% @ "
        f"{gs['actual_coverage_pct']:.1f}% coverage (gain: {gs['accuracy_gain_pct']:+.1f} pts | AURC={aurc:.3f})"
    )
    print(
        f"  Flagged for Review : {gs['flagged_clips']} clips "
        f"(caught {gs['flagged_errors_caught']} errors = {gs['flagged_error_precision_pct']:.1f}% precision, "
        f"{gs['error_catch_lift_over_random']:.2f}x random base rate)"
    )
    print(f"  Risk-Coverage Plot : {report['risk_coverage_plot_path']}")


if __name__ == "__main__":
    main()
