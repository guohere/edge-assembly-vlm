"""Milestone 2: Workstation & Hand/Part ROI Tracker using YOLO + ByteTrack.

Tracks workers, hands, and active assembly components across sequential clip
frames, computes a temporally smoothed Active Workstation Crop, and updates
Qwen3-VL dataset JSONL files with ROI-cropped frames and per-frame tracking
metadata (for downstream evaluation and annotated video rendering).

Supports:
  - `--skip-tracking`: Pass through raw full-frame clips for clean ablation.
  - `--dry-run`: Pure OpenCV CPU skin/motion/contour heuristic tracker (no YOLO
    weight download or GPU required) for fast local smoke tests.
  - `--max-samples`: Limit clips processed per split.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from src.data.schema import (
    DEFAULT_MAX_PIXELS,
    format_qwen3_vl_conversation,
    resolve_default_output_dir,
    validate_qwen3_vl_conversation,
)

# COCO class IDs relevant to shop-floor furniture/workstation assembly
PERSON_CLASS_ID = 0
WORKSTATION_OBJECT_IDS = {
    24,  # backpack / toolbag
    26,  # handbag / parts bag
    39,  # bottle
    43,  # knife / utility tool
    56,  # chair
    57,  # couch / frame
    59,  # bed / large frame
    60,  # dining table / workbench
    76,  # scissors / hand tool
}


@dataclass
class DetectionBox:
    """Single tracked detection box in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float
    track_id: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clamp_box(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Clamp an (x1, y1, x2, y2) bounding box cleanly within image bounds."""
    x1 = max(0, min(width - 1, int(round(box[0]))))
    y1 = max(0, min(height - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(width, int(round(box[2]))))
    y2 = max(y1 + 1, min(height, int(round(box[3]))))
    return (x1, y1, x2, y2)


def detect_hand_skin_regions(
    frame_bgr: np.ndarray,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.25,
) -> List[DetectionBox]:
    """Propose hand/forearm bounding boxes via YCrCb skin-tone segmentation."""
    h, w = frame_bgr.shape[:2]
    frame_area = float(h * w)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([40, 133, 77], dtype=np.uint8)
    upper = np.array([245, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[DetectionBox] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        area = cv2.contourArea(contour)
        if area < frame_area * min_area_ratio or area > frame_area * max_area_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        conf = min(0.95, 0.55 + (area / (frame_area * 0.05)) * 0.35)
        boxes.append(
            DetectionBox(
                x1=x,
                y1=y,
                x2=x + bw,
                y2=y + bh,
                label="hand_roi",
                confidence=round(float(conf), 3),
                track_id=-1,
            )
        )
    return boxes


def detect_motion_regions(
    prev_bgr: Optional[np.ndarray],
    curr_bgr: np.ndarray,
    diff_threshold: int = 18,
    min_area_ratio: float = 0.004,
) -> List[DetectionBox]:
    """Detect actively moving assembly parts/gloved hands via frame differencing."""
    if prev_bgr is None or prev_bgr.shape != curr_bgr.shape:
        return []

    h, w = curr_bgr.shape[:2]
    frame_area = float(h * w)
    prev_gray = cv2.GaussianBlur(cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    curr_gray = cv2.GaussianBlur(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    thresh = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[DetectionBox] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        area = cv2.contourArea(contour)
        if area < frame_area * min_area_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        boxes.append(
            DetectionBox(
                x1=x,
                y1=y,
                x2=x + bw,
                y2=y + bh,
                label="active_part",
                confidence=0.72,
                track_id=-1,
            )
        )
    return boxes


def _box_iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / float(area_a + area_b - inter)


class WorkstationTracker:
    """Unified YOLO+ByteTrack tracker with deterministic OpenCV CPU fallback."""

    def __init__(
        self,
        yolo_weights: str = "yolo11n.pt",
        conf_threshold: float = 0.25,
        dry_run: bool = False,
    ) -> None:
        self.yolo_weights = yolo_weights
        self.conf_threshold = conf_threshold
        self.dry_run = dry_run
        self._model: Any = None
        self._backend: str = "opencv_cpu_heuristic"

        if not dry_run:
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(yolo_weights)
                self._backend = f"ultralytics_bytetrack({yolo_weights})"
            except Exception as exc:  # pragma: no cover - depends on runtime env
                print(
                    f"[tracking] Warning: could not load YOLO ({exc}); "
                    "falling back to OpenCV CPU heuristic tracker."
                )
                self._model = None
                self._backend = "opencv_cpu_heuristic"

    @property
    def backend_name(self) -> str:
        return self._backend

    def reset_clip_state(self) -> None:
        """Reset ByteTrack internal tracker state between independent video clips."""
        if self._model is not None:
            predictor = getattr(self._model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []

    def track_clip(self, frames_bgr: Sequence[np.ndarray]) -> List[List[DetectionBox]]:
        """Track worker, hands, and active workstation parts across clip frames."""
        self.reset_clip_state()
        per_frame_dets: List[List[DetectionBox]] = []
        prev_bgr: Optional[np.ndarray] = None
        prev_tracked: List[DetectionBox] = []
        next_track_id = 1

        for frame_bgr in frames_bgr:
            frame_dets: List[DetectionBox] = []

            if self._model is not None:
                results = self._model.track(
                    source=frame_bgr,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=self.conf_threshold,
                    verbose=False,
                )
                if results and results[0].boxes is not None:
                    boxes_obj = results[0].boxes
                    xyxy = boxes_obj.xyxy.cpu().numpy()
                    cls_ids = boxes_obj.cls.cpu().numpy().astype(int)
                    confs = boxes_obj.conf.cpu().numpy()
                    track_ids = (
                        boxes_obj.id.cpu().numpy().astype(int)
                        if boxes_obj.id is not None
                        else [-1] * len(xyxy)
                    )
                    names = results[0].names or {}
                    for coords, cid, conf, tid in zip(xyxy, cls_ids, confs, track_ids):
                        if cid == PERSON_CLASS_ID:
                            label = "worker"
                        elif cid in WORKSTATION_OBJECT_IDS:
                            label = f"part:{names.get(int(cid), str(cid))}"
                        else:
                            continue
                        x1, y1, x2, y2 = clamp_box(
                            tuple(coords.tolist()), frame_bgr.shape[1], frame_bgr.shape[0]
                        )
                        frame_dets.append(
                            DetectionBox(
                                x1=x1,
                                y1=y1,
                                x2=x2,
                                y2=y2,
                                label=label,
                                confidence=round(float(conf), 3),
                                track_id=int(tid),
                            )
                        )
            else:
                # Lightweight CPU heuristic: edge-dense workstation objects + foreground worker
                frame_dets.extend(self._detect_cpu_foreground(frame_bgr))

            # Always augment with hand skin proposals & temporal motion regions
            frame_dets.extend(detect_hand_skin_regions(frame_bgr))
            frame_dets.extend(detect_motion_regions(prev_bgr, frame_bgr))

            # Assign lightweight IoU-consistent track IDs for detections without ByteTrack IDs
            for det in frame_dets:
                if det.track_id >= 0:
                    continue
                best_iou = 0.0
                best_tid = -1
                for pdet in prev_tracked:
                    if pdet.label != det.label:
                        continue
                    iou = _box_iou(det, pdet)
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = pdet.track_id
                if best_iou >= 0.25 and best_tid >= 0:
                    det.track_id = best_tid
                else:
                    det.track_id = next_track_id
                    next_track_id += 1

            per_frame_dets.append(frame_dets)
            prev_bgr = frame_bgr
            prev_tracked = frame_dets

        return per_frame_dets

    @staticmethod
    def _detect_cpu_foreground(frame_bgr: np.ndarray) -> List[DetectionBox]:
        """CPU fallback detector finding prominent worker & assembly part contours."""
        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: List[DetectionBox] = []
        for idx, contour in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:3]):
            area = cv2.contourArea(contour)
            if area < frame_area * 0.015 or area > frame_area * 0.85:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            label = "worker" if idx == 0 and bh >= bw * 0.9 else "part:workstation_object"
            boxes.append(
                DetectionBox(
                    x1=x,
                    y1=y,
                    x2=x + bw,
                    y2=y + bh,
                    label=label,
                    confidence=0.78 if label == "worker" else 0.70,
                    track_id=-1,
                )
            )
        return boxes


def compute_workstation_roi_box(
    detections: Sequence[DetectionBox],
    frame_w: int,
    frame_h: int,
    padding_ratio: float = 0.14,
    min_crop_ratio: float = 0.35,
) -> Tuple[int, int, int, int]:
    """Compute a padded Active Workstation ROI box focused tightly on hands & active parts."""
    if not detections:
        # Center-biased workbench fallback
        mx, my = int(frame_w * 0.12), int(frame_h * 0.12)
        return clamp_box((mx, my, frame_w - mx, frame_h - my), frame_w, frame_h)

    # Prioritize hands + active moving parts so small fasteners/dowels get high pixel density
    hand_part_boxes: List[Tuple[float, float, float, float]] = []
    worker_boxes: List[Tuple[float, float, float, float]] = []
    for det in detections:
        if det.label == "worker":
            # Focus on middle/lower working torso (hands/arms zone), trimming ceiling & floor
            wy1 = det.y1 + 0.28 * (det.y2 - det.y1)
            wy2 = det.y1 + 0.90 * (det.y2 - det.y1)
            worker_boxes.append((float(det.x1), float(wy1), float(det.x2), float(wy2)))
        else:
            hand_part_boxes.append((float(det.x1), float(det.y1), float(det.x2), float(det.y2)))

    # Use hands + active parts directly when detected; fall back to worker box if none found
    selected = hand_part_boxes if hand_part_boxes else worker_boxes
    ux1 = min(b[0] for b in selected)
    uy1 = min(b[1] for b in selected)
    ux2 = max(b[2] for b in selected)
    uy2 = max(b[3] for b in selected)

    bw = max(1.0, ux2 - ux1)
    bh = max(1.0, uy2 - uy1)
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio
    x1, y1, x2, y2 = ux1 - pad_x, uy1 - pad_y, ux2 + pad_x, uy2 + pad_y

    # Enforce minimum crop span so workstation context is preserved
    min_w = frame_w * min_crop_ratio
    min_h = frame_h * min_crop_ratio
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    cur_w = max(min_w, x2 - x1)
    cur_h = max(min_h, y2 - y1)

    x1 = cx - 0.5 * cur_w
    x2 = cx + 0.5 * cur_w
    y1 = cy - 0.5 * cur_h
    y2 = cy + 0.5 * cur_h

    # Shift back inside bounds if expanded past an edge
    if x1 < 0:
        x2 = min(float(frame_w), x2 - x1)
        x1 = 0.0
    if x2 > frame_w:
        x1 = max(0.0, x1 - (x2 - frame_w))
        x2 = float(frame_w)
    if y1 < 0:
        y2 = min(float(frame_h), y2 - y1)
        y1 = 0.0
    if y2 > frame_h:
        y1 = max(0.0, y1 - (y2 - frame_h))
        y2 = float(frame_h)

    return clamp_box((x1, y1, x2, y2), frame_w, frame_h)


def smooth_roi_boxes(
    raw_boxes: Sequence[Tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    alpha: float = 0.35,
) -> List[Tuple[int, int, int, int]]:
    """Apply zero-phase forward-backward EMA smoothing to eliminate ROI crop jitter."""
    if not raw_boxes:
        return []
    if len(raw_boxes) == 1:
        return [clamp_box(raw_boxes[0], frame_w, frame_h)]

    arr = np.asarray(raw_boxes, dtype=np.float32)

    # Forward EMA
    fwd = np.empty_like(arr)
    fwd[0] = arr[0]
    for i in range(1, len(arr)):
        fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]

    # Backward EMA for zero-lag stabilization
    bwd = np.empty_like(arr)
    bwd[-1] = fwd[-1]
    for i in range(len(arr) - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]

    return [clamp_box(tuple(row.tolist()), frame_w, frame_h) for row in bwd]


def crop_and_save_clip_roi(
    frame_paths: Sequence[str | Path],
    clip_crop_dir: Path,
    tracker: Optional[WorkstationTracker],
    skip_tracking: bool = False,
    padding_ratio: float = 0.18,
    ema_alpha: float = 0.35,
) -> Tuple[List[str], List[Dict[str, Any]], float]:
    """Track & crop a multi-frame clip, returning output paths, boxes, and avg area ratio."""
    frames_bgr: List[np.ndarray] = []
    for fp in frame_paths:
        with Image.open(fp) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"))
        frames_bgr.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    h, w = frames_bgr[0].shape[:2]
    if skip_tracking or tracker is None:
        full_box = [0, 0, w, h]
        meta = [
            {
                "frame_index": idx,
                "frame_size": [w, h],
                "roi_box": full_box,
                "detections": [],
            }
            for idx in range(len(frames_bgr))
        ]
        return [Path(p).resolve().as_posix() for p in frame_paths], meta, 1.0

    per_frame_dets = tracker.track_clip(frames_bgr)
    raw_rois = [
        compute_workstation_roi_box(
            dets,
            frame_w=w,
            frame_h=h,
            padding_ratio=padding_ratio,
        )
        for dets in per_frame_dets
    ]
    smoothed_rois = smooth_roi_boxes(raw_rois, frame_w=w, frame_h=h, alpha=ema_alpha)

    clip_crop_dir.mkdir(parents=True, exist_ok=True)
    cropped_paths: List[str] = []
    tracking_meta: List[Dict[str, Any]] = []
    area_ratios: List[float] = []

    for idx, (frame_bgr, dets, roi) in enumerate(zip(frames_bgr, per_frame_dets, smoothed_rois)):
        x1, y1, x2, y2 = roi
        crop_bgr = frame_bgr[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        out_path = clip_crop_dir / f"frame_{idx:02d}_roi.jpg"
        Image.fromarray(crop_rgb).save(out_path, quality=90)
        cropped_paths.append(out_path.resolve().as_posix())

        area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, w * h))
        area_ratios.append(area_ratio)
        tracking_meta.append(
            {
                "frame_index": idx,
                "frame_size": [w, h],
                "roi_box": [x1, y1, x2, y2],
                "detections": [d.to_dict() for d in dets],
            }
        )

    mean_area_ratio = float(np.mean(area_ratios)) if area_ratios else 1.0
    return cropped_paths, tracking_meta, round(mean_area_ratio, 4)


def run_station_tracking(
    output_dir: Path,
    prepared_dir: Optional[Path] = None,
    yolo_weights: str = "yolo11n.pt",
    skip_tracking: bool = False,
    padding_ratio: float = 0.18,
    ema_alpha: float = 0.35,
    max_samples: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Process prepared dataset splits into ROI-cropped tracked dataset JSONL files."""
    src_dir = prepared_dir if prepared_dir is not None else output_dir / "prepared_data"
    meta_path = src_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset metadata not found at {meta_path}. Run Milestone 1 first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    allowed_labels = metadata.get("label_vocabulary")
    max_pixels = int(metadata.get("max_pixels", DEFAULT_MAX_PIXELS))
    num_frames = int(metadata.get("num_frames_per_clip", 8))

    tracker = (
        None
        if skip_tracking
        else WorkstationTracker(yolo_weights=yolo_weights, dry_run=dry_run)
    )

    tracked_data_dir = output_dir / "tracked_data"
    tracked_frames_root = output_dir / "tracked_frames"
    tracked_data_dir.mkdir(parents=True, exist_ok=True)

    split_counts: Dict[str, int] = {}
    all_area_ratios: List[float] = []
    total_detections = 0
    remaining_budget = max_samples

    for split_name in ("train", "val", "test"):
        in_jsonl = src_dir / f"{split_name}.jsonl"
        out_jsonl = tracked_data_dir / f"{split_name}.jsonl"
        records: List[Dict[str, Any]] = []
        if in_jsonl.exists():
            for line in in_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))

        if remaining_budget is not None:
            records = records[: max(0, remaining_budget)]
            remaining_budget = max(0, remaining_budget - len(records))

        # Resume & dedup support: reuse already-tracked crops by `source_clip_id`
        cached_by_id: Dict[str, Dict[str, Any]] = {}
        if out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                prev_rec = json.loads(line)
                if prev_rec.get("tracking_applied") == (not skip_tracking) and all(
                    Path(p).exists() for p in prev_rec.get("frame_paths", [])
                ):
                    key = str(prev_rec.get("source_clip_id") or prev_rec["clip_id"])
                    cached_by_id[key] = prev_rec

        updated_records: List[Dict[str, Any]] = []
        for rec in records:
            raw_paths = rec.get("raw_frame_paths") or rec["frame_paths"]
            src_key = str(rec.get("source_clip_id") or rec["clip_id"])
            cached = cached_by_id.get(src_key)
            if cached is not None:
                # Reuse existing ROI crops & boxes (fast!), but refresh labels/messages from prepared_data
                roi_paths = cached["frame_paths"]
                tracking_meta = cached.get("tracking_boxes", [])
                mean_area = float(cached.get("roi_area_ratio", 1.0))
            else:
                clip_dir = tracked_frames_root / split_name / src_key
                roi_paths, tracking_meta, mean_area = crop_and_save_clip_roi(
                    frame_paths=raw_paths,
                    clip_crop_dir=clip_dir,
                    tracker=tracker,
                    skip_tracking=skip_tracking,
                    padding_ratio=padding_ratio,
                    ema_alpha=ema_alpha,
                )
                cached_by_id[src_key] = {
                    "frame_paths": roi_paths,
                    "tracking_boxes": tracking_meta,
                    "roi_area_ratio": mean_area,
                }
            all_area_ratios.append(mean_area)
            total_detections += sum(len(m["detections"]) for m in tracking_meta)

            updated = dict(rec)
            updated["raw_frame_paths"] = [Path(p).resolve().as_posix() for p in raw_paths]
            updated["frame_paths"] = roi_paths
            updated["tracking_applied"] = not skip_tracking
            updated["roi_area_ratio"] = mean_area
            updated["tracking_boxes"] = tracking_meta

            messages = format_qwen3_vl_conversation(
                frame_paths=roi_paths,
                timestamps_sec=updated["timestamps_sec"],
                target=updated["target"],
                allowed_labels=allowed_labels,
                max_pixels=max_pixels,
            )
            validate_qwen3_vl_conversation(
                messages=messages,
                expected_frame_paths=roi_paths,
                expected_num_frames=num_frames,
                max_pixels_limit=max_pixels,
                require_assistant=True,
            )
            updated["messages"] = messages
            updated_records.append(updated)

        with out_jsonl.open("w", encoding="utf-8") as fh:
            for rec in updated_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        split_counts[split_name] = len(updated_records)

    # Copy updated metadata alongside tracked JSONL splits
    tracked_meta = dict(metadata)
    tracked_meta["tracking_applied"] = not skip_tracking
    tracked_meta["tracker_backend"] = "disabled (--skip-tracking)" if skip_tracking else tracker.backend_name  # type: ignore[union-attr]
    tracked_meta["mean_roi_area_ratio"] = (
        round(float(np.mean(all_area_ratios)), 4) if all_area_ratios else 1.0
    )
    tracked_meta["total_detections"] = total_detections
    tracked_meta["tracked_split_counts"] = split_counts
    (tracked_data_dir / "metadata.json").write_text(
        json.dumps(tracked_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = {
        "tracked_data_dir": tracked_data_dir.resolve().as_posix(),
        "tracking_applied": not skip_tracking,
        "tracker_backend": tracked_meta["tracker_backend"],
        "split_counts": split_counts,
        "mean_roi_area_ratio": tracked_meta["mean_roi_area_ratio"],
        "total_detections": total_detections,
    }
    (tracked_data_dir / "tracking_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO + ByteTrack workstation/hand ROI tracking & cropping on assembly clips."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_default_output_dir(),
        help="Root output directory containing `prepared_data/` and receiving `tracked_data/`.",
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=None,
        help="Optional explicit path to prepared_data directory.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default="yolo11n.pt",
        help="Ultralytics YOLO weights (e.g., yolo11n.pt or yolov8n.pt).",
    )
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=0.18,
        help="Padding ratio added around the union worker/hand/part bounding box.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.35,
        help="Forward-backward EMA smoothing factor for stabilized workstation ROI crops.",
    )
    parser.add_argument(
        "--skip-tracking",
        action="store_true",
        help="Bypass ROI cropping and keep raw full-frame clips for ablation comparison.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total clips processed across splits (for CPU smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use lightweight OpenCV CPU heuristic tracker instead of downloading YOLO weights.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = run_station_tracking(
        output_dir=Path(args.output_dir),
        prepared_dir=args.prepared_dir,
        yolo_weights=args.yolo_weights,
        skip_tracking=args.skip_tracking,
        padding_ratio=args.padding_ratio,
        ema_alpha=args.ema_alpha,
        max_samples=args.max_samples,
        dry_run=args.dry_run,
    )
    print("[done] Station ROI tracking completed.")
    print(f"  Output directory   : {summary['tracked_data_dir']}")
    print(f"  Backend            : {summary['tracker_backend']}")
    print(f"  Split counts       : {summary['split_counts']}")
    print(f"  Mean ROI area ratio: {summary['mean_roi_area_ratio']:.3f}")
    print(f"  Total detections   : {summary['total_detections']}")


if __name__ == "__main__":
    main()
