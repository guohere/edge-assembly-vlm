"""Milestone 5C: Annotated Factory Demo Video & GIF Renderer.

Generates a side-by-side MP4 (`results/factory_demo.mp4`) and animated GIF
(`results/factory_demo.gif`) showcasing:
  - Left : Live shop-floor assembly frames overlaid with ByteTrack worker,
           hand, and active-part bounding boxes + stabilized Workstation ROI.
  - Right: Predicted assembly step, confidence meter (PASS vs. FLAGGED FOR
           REVIEW), model precision badge (`INT4 Edge`), inference latency (ms),
           and a rolling clip-level step timeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.schema import resolve_default_output_dir
from src.train.vlm_utils import load_jsonl


def _load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_left_video_panel(
    frame_path: Path,
    tracking_frame_meta: Optional[Dict[str, Any]],
    timestamp_sec: float,
    clip_idx: int,
    panel_size: Tuple[int, int] = (480, 380),
) -> Image.Image:
    """Render left panel: raw assembly frame + ByteTrack boxes + Workstation ROI."""
    pw, ph = panel_size
    with Image.open(frame_path) as opened:
        rgb = opened.convert("RGB")
    orig_w, orig_h = rgb.size

    # Aspect-ratio preserving letterbox inside panel
    scale = min(pw / float(orig_w), ph / float(orig_h))
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    off_x, off_y = (pw - new_w) // 2, (ph - new_h) // 2

    canvas = Image.new("RGB", (pw, ph), (18, 22, 28))
    canvas.paste(rgb.resize((new_w, new_h), Image.Resampling.BILINEAR), (off_x, off_y))
    draw = ImageDraw.Draw(canvas)
    font_sm = _load_font(12)

    def _map_box(box: Sequence[int]) -> Tuple[int, int, int, int]:
        return (
            off_x + int(round(box[0] * scale)),
            off_y + int(round(box[1] * scale)),
            off_x + int(round(box[2] * scale)),
            off_y + int(round(box[3] * scale)),
        )

    if tracking_frame_meta:
        # Draw stabilized Active Workstation ROI rectangle
        roi = tracking_frame_meta.get("roi_box")
        if roi and len(roi) == 4:
            rx1, ry1, rx2, ry2 = _map_box(roi)
            draw.rectangle([rx1, ry1, rx2, ry2], outline=(46, 204, 113), width=3)
            draw.rectangle([rx1, max(0, ry1 - 18), min(pw, rx1 + 130), ry1], fill=(46, 204, 113))
            draw.text((rx1 + 4, max(0, ry1 - 16)), "WORKSTATION ROI", fill=(10, 15, 18), font=font_sm)

        # Draw individual ByteTrack worker / hand / active-part detections
        for det in tracking_frame_meta.get("detections", []):
            bx1, by1, bx2, by2 = _map_box([det["x1"], det["y1"], det["x2"], det["y2"]])
            lbl = str(det.get("label", "obj"))
            tid = det.get("track_id", -1)
            if lbl == "worker":
                color = (0, 210, 255)
            elif "hand" in lbl:
                color = (255, 193, 7)
            else:
                color = (255, 112, 67)
            draw.rectangle([bx1, by1, bx2, by2], outline=color, width=2)
            tag = f"{lbl}#{tid}" if tid >= 0 else lbl
            draw.text((bx1 + 3, max(0, by1 + 2)), tag, fill=color, font=font_sm)

    # Top-left HUD bar
    draw.rectangle([0, 0, pw, 28], fill=(12, 16, 22))
    draw.text(
        (10, 6),
        f"STATION-01 | CLIP {clip_idx + 1:02d} | t = {timestamp_sec:.1f}s",
        fill=(230, 238, 245),
        font=font_sm,
    )
    return canvas


def _draw_right_telemetry_panel(
    rec: Dict[str, Any],
    timeline: Sequence[Tuple[str, str]],
    current_clip_idx: int,
    precision_badge: str = "INT4 Edge",
    panel_size: Tuple[int, int] = (480, 380),
) -> Image.Image:
    """Render right telemetry dashboard: step, confidence bar, latency & timeline."""
    pw, ph = panel_size
    panel = Image.new("RGB", (pw, ph), (22, 27, 34))
    draw = ImageDraw.Draw(panel)

    font_title = _load_font(16)
    font_big = _load_font(19)
    font_med = _load_font(14)
    font_sm = _load_font(12)

    # Header bar + model precision badge
    draw.rectangle([0, 0, pw, 40], fill=(30, 38, 48))
    draw.text((16, 11), "QWEN3-VL-4B EDGE MONITOR", fill=(235, 242, 250), font=font_title)
    draw.rounded_rectangle([pw - 118, 8, pw - 14, 32], radius=6, fill=(37, 99, 235))
    draw.text((pw - 106, 12), precision_badge, fill=(255, 255, 255), font=font_sm)

    pred_label = rec.get("smoothed_step_label") or (
        rec["prediction"]["step_label"] if rec.get("prediction") else "parse_error"
    )
    gt_label = rec.get("ground_truth", {}).get("step_label", "unknown")
    phase = (
        rec["prediction"]["phase"]
        if rec.get("prediction")
        else rec.get("ground_truth", {}).get("phase", "subassembly")
    )
    conf = float(rec.get("gate_score", rec.get("step_label_confidence", 0.0)))
    uncertainty = float(rec.get("uncertainty", 0.0))
    decision = str(rec.get("gate_decision", "PASS"))
    latency_ms = float(rec.get("latency_ms", 0.0))

    # Predicted Assembly Step block
    draw.text((16, 54), "PREDICTED ASSEMBLY STEP", fill=(148, 163, 184), font=font_sm)
    pretty_step = pred_label.replace("_", " ").upper()
    draw.text((16, 74), pretty_step[:34], fill=(248, 250, 252), font=font_big)
    draw.text(
        (16, 102),
        f"Phase: {phase}   |   Ground Truth: {gt_label}",
        fill=(180, 194, 210),
        font=font_sm,
    )

    # Reliability Gate status pill
    is_pass = decision == "PASS"
    badge_bg = (22, 163, 74) if is_pass else (217, 119, 6)
    badge_txt = "PASS — AUTOMATED LOGGING" if is_pass else "FLAGGED FOR HUMAN REVIEW"
    draw.rounded_rectangle([16, 130, pw - 16, 166], radius=8, fill=badge_bg)
    draw.text((28, 140), badge_txt, fill=(255, 255, 255), font=font_med)

    # Confidence meter
    draw.text(
        (16, 182),
        f"CONFIDENCE METER   ({conf * 100.0:.1f}%  |  u(x) = {uncertainty:.3f})",
        fill=(148, 163, 184),
        font=font_sm,
    )
    bar_x1, bar_y1, bar_x2, bar_y2 = 16, 204, pw - 16, 228
    draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=6, fill=(45, 55, 72))
    fill_w = max(8, int((bar_x2 - bar_x1) * max(0.0, min(1.0, conf))))
    bar_color = (34, 197, 94) if is_pass else (245, 158, 11)
    draw.rounded_rectangle([bar_x1, bar_y1, bar_x1 + fill_w, bar_y2], radius=6, fill=bar_color)

    # Latency & edge hardware telemetry
    fps_clips = (1000.0 / latency_ms) if latency_ms > 1e-3 else 0.0
    draw.text((16, 246), "EDGE INFERENCE TELEMETRY", fill=(148, 163, 184), font=font_sm)
    draw.rounded_rectangle([16, 266, pw - 16, 304], radius=6, fill=(30, 38, 48))
    draw.text(
        (26, 277),
        f"Latency: {latency_ms:.1f} ms / 8-frame clip   ({fps_clips:.2f} clips/s)",
        fill=(226, 232, 240),
        font=font_med,
    )

    # Step timeline bar across clips
    draw.text((16, 318), "STATION STEP TIMELINE", fill=(148, 163, 184), font=font_sm)
    n_tl = max(1, len(timeline))
    seg_w = (pw - 32) / float(n_tl)
    for idx, (_lbl, dec) in enumerate(timeline):
        sx1 = int(16 + idx * seg_w)
        sx2 = int(16 + (idx + 1) * seg_w) - 3
        col = (34, 197, 94) if dec == "PASS" else (245, 158, 11)
        outline = (255, 255, 255) if idx == current_clip_idx else col
        draw.rectangle([sx1, 338, max(sx1 + 4, sx2), 362], fill=col, outline=outline, width=2)

    return panel


def render_annotated_demo(
    output_dir: Path,
    predictions_path: Optional[Path] = None,
    precision_badge: str = "INT4 Edge",
    fps: float = 4.0,
    max_clips: int = 8,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Render side-by-side MP4 and GIF demo videos from gated clip predictions."""
    results_dir = output_dir / "results"
    if predictions_path is None:
        candidates = [
            results_dir / "gated_predictions.jsonl",
            results_dir / "predictions_finetuned_int4.jsonl",
            output_dir / "tracked_data" / "test.jsonl",
            output_dir / "prepared_data" / "test.jsonl",
        ]
        pred_file = next((p for p in candidates if p.exists()), None)
        if pred_file is None:
            raise FileNotFoundError(
                f"No gated predictions or test clips found under {output_dir}."
            )
    else:
        pred_file = predictions_path

    records = load_jsonl(pred_file, max_samples=max_clips)
    if not records:
        raise RuntimeError(f"No clip records found in {pred_file}.")

    timeline = [
        (
            r.get("smoothed_step_label")
            or (r.get("prediction") or {}).get("step_label")
            or r.get("target", {}).get("step_label", "step"),
            str(r.get("gate_decision", "PASS")),
        )
        for r in records
    ]

    composed_frames: List[Image.Image] = []
    for clip_idx, rec in enumerate(records):
        raw_frames = rec.get("raw_frame_paths") or rec["frame_paths"]
        timestamps = rec.get("timestamps_sec") or [round(i * 0.5, 1) for i in range(len(raw_frames))]
        tracking_boxes = rec.get("tracking_boxes") or [None] * len(raw_frames)

        for f_idx, (fp, ts) in enumerate(zip(raw_frames, timestamps)):
            t_meta = tracking_boxes[f_idx] if f_idx < len(tracking_boxes) else None
            left = _draw_left_video_panel(
                frame_path=Path(fp),
                tracking_frame_meta=t_meta,
                timestamp_sec=float(ts),
                clip_idx=clip_idx,
            )
            right = _draw_right_telemetry_panel(
                rec=rec,
                timeline=timeline,
                current_clip_idx=clip_idx,
                precision_badge=precision_badge,
            )
            combined = Image.new("RGB", (left.width + right.width, left.height))
            combined.paste(left, (0, 0))
            combined.paste(right, (left.width, 0))
            composed_frames.append(combined)

    results_dir.mkdir(parents=True, exist_ok=True)
    gif_path = results_dir / "factory_demo.gif"
    mp4_path = results_dir / "factory_demo.mp4"

    # Save animated GIF using Pillow (zero external codecs needed)
    duration_ms = max(80, int(round(1000.0 / max(0.5, fps))))
    composed_frames[0].save(
        gif_path,
        save_all=True,
        append_images=composed_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    # Save MP4 using OpenCV VideoWriter
    w, h = composed_frames[0].size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (w, h))
    for pil_frame in composed_frames:
        bgr = cv2.cvtColor(np.asarray(pil_frame), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()

    return {
        "dry_run": dry_run,
        "source_predictions": pred_file.resolve().as_posix(),
        "num_clips_rendered": len(records),
        "num_frames_rendered": len(composed_frames),
        "frame_size": [w, h],
        "fps": fps,
        "gif_path": gif_path.resolve().as_posix(),
        "mp4_path": mp4_path.resolve().as_posix(),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render side-by-side annotated MP4 + GIF factory demo video."
    )
    parser.add_argument("--output-dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--precision-badge", type=str, default="INT4 Edge")
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    info = render_annotated_demo(
        output_dir=Path(args.output_dir),
        predictions_path=args.predictions_path,
        precision_badge=args.precision_badge,
        fps=args.fps,
        max_clips=args.max_samples,
        dry_run=args.dry_run,
    )
    print("[done] Annotated factory demo rendered.")
    print(f"  Clips rendered : {info['num_clips_rendered']} ({info['num_frames_rendered']} frames)")
    print(f"  GIF            : {info['gif_path']}")
    print(f"  MP4            : {info['mp4_path']}")


if __name__ == "__main__":
    main()
