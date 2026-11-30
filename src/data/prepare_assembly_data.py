"""Milestone 1: Dataset preparation & temporal clip builder for Ryenhails/ikea-bench.

Downloads `Ryenhails/ikea-bench` via `huggingface_hub.snapshot_download`, groups
sequential assembly video frames by video ID and procedural step, samples uniform
T=8 frame temporal clips with explicit relative timestamps, performs leakage-free
video-ID-grouped train/val/test splitting, detects the top-4 visually similar
("look-alike") step pairs, and exports Qwen3-VL conversational JSONL files.

Supports `--dry-run` and `--max-samples` for fast local CPU smoke testing without
requiring network access or a GPU.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from src.data.schema import (
    CANONICAL_STEP_LABELS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_NUM_FRAMES,
    format_qwen3_vl_conversation,
    resolve_default_output_dir,
    validate_qwen3_vl_conversation,
)

DATASET_REPO_ID = "Ryenhails/ikea-bench"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Deterministic keyword rules mapping IKEA assembly action descriptions -> 7 balanced shop-floor actions.
# Ordered from most specific (tools/fasteners/parts) to general structural assembly.
CANONICAL_STEP_RULES: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    (
        "tighten_cam_lock",
        "fastening",
        ("cam lock", "cam-lock", "cam nut", "camlock", "eccentric", "quarter turn"),
    ),
    (
        "fasten_screw",
        "fastening",
        (
            "screw",
            "bolt",
            "allen",
            "hex key",
            "screwdriver",
            "wrench",
            "nut",
            "washer",
            "fasten",
            "tighten",
            "drill",
        ),
    ),
    (
        "insert_wooden_dowel",
        "subassembly",
        ("dowel", "peg", "wooden pin", "wood pin", "plug", "pin into"),
    ),
    (
        "attach_leg",
        "subassembly",
        ("leg", "foot", "feet", "caster", "wheel", "vertical post", "posts into", "post into", "base support"),
    ),
    (
        "install_shelf_or_slat",
        "final_assembly",
        (
            "shelf",
            "shelves",
            "slat",
            "slats",
            "top board",
            "seat board",
            "seat panel",
            "tabletop",
            "bench top",
            "drawer",
            "rack",
            "back panel",
            "backboard",
            "rear panel",
            "nail",
            "hammer",
            "backing",
        ),
    ),
    (
        "attach_rail_or_bracket",
        "subassembly",
        ("rail", "bracket", "crossbar", "cross-bar", "cross bar", "stretcher", "bar", "rod", "hinge", "runner", "brace", "backrest", "armrest", "tube"),
    ),
    (
        "align_panel",
        "subassembly",
        (
            "panel",
            "side frame",
            "side piece",
            "board",
            "frame",
            "align",
            "position",
            "place",
            "attach",
            "connect",
            "insert",
            "flip",
            "turn over",
            "reposition",
            "unpack",
        ),
    ),
)

# Synthetic profiles used by --dry-run (intentionally includes look-alike pairs!)
SYNTHETIC_STEP_PROFILES: List[Dict[str, Any]] = [
    {
        "step_label": "insert_wooden_dowel",
        "phase": "subassembly",
        "hands_active": True,
        "summary": "Worker aligns and presses wooden dowel into pre-drilled side panel hole.",
        "base_rgb": (175, 148, 118),
        "accent_rgb": (205, 165, 115),
        "shape": "small_pin",
    },
    {
        "step_label": "fasten_screw",
        "phase": "fastening",
        "hands_active": True,
        "summary": "Worker drives metal screw into side panel joint using hex key.",
        "base_rgb": (172, 146, 120),
        "accent_rgb": (195, 168, 125),
        "shape": "small_pin",
    },
    {
        "step_label": "tighten_cam_lock",
        "phase": "fastening",
        "hands_active": True,
        "summary": "Worker rotates circular cam lock clockwise to secure joint.",
        "base_rgb": (168, 145, 122),
        "accent_rgb": (185, 165, 130),
        "shape": "small_pin",
    },
    {
        "step_label": "align_panel",
        "phase": "subassembly",
        "hands_active": True,
        "summary": "Worker positions vertical side panel flush against frame edge.",
        "base_rgb": (145, 152, 162),
        "accent_rgb": (210, 205, 195),
        "shape": "wide_board",
    },
    {
        "step_label": "install_shelf_or_slat",
        "phase": "final_assembly",
        "hands_active": True,
        "summary": "Worker lowers horizontal shelf board onto mounting pins inside frame.",
        "base_rgb": (142, 150, 160),
        "accent_rgb": (205, 200, 190),
        "shape": "wide_board",
    },
    {
        "step_label": "attach_leg",
        "phase": "subassembly",
        "hands_active": True,
        "summary": "Worker seats support leg into corner mounting bracket.",
        "base_rgb": (120, 135, 125),
        "accent_rgb": (85, 95, 90),
        "shape": "vertical_post",
    },
    {
        "step_label": "attach_rail_or_bracket",
        "phase": "subassembly",
        "hands_active": True,
        "summary": "Worker mounts metal support rail across frame uprights.",
        "base_rgb": (124, 138, 128),
        "accent_rgb": (92, 100, 96),
        "shape": "vertical_post",
    },
    {
        "step_label": "flip_or_reposition_frame",
        "phase": "final_assembly",
        "hands_active": True,
        "summary": "Worker lifts and flips assembled furniture frame upright on workstation.",
        "base_rgb": (95, 110, 135),
        "accent_rgb": (180, 140, 100),
        "shape": "frame_box",
    },
]


@dataclass
class RawStepSegment:
    """A single contiguous procedural step segment from one assembly video."""

    segment_id: str
    video_id: str
    category: str
    product: str
    step_num: int
    frame_paths: List[Path]
    raw_timestamps_sec: List[Optional[float]]
    raw_description: str


def parse_timestamp_from_filename(path: Path) -> Optional[float]:
    """Extract timestamp in seconds from filenames like `frame_00_t52.3s.jpg`."""
    match = re.search(r"_t(\d+(?:\.\d+)?)s", path.stem, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def parse_frame_index_from_filename(path: Path) -> int:
    """Extract numeric frame index for deterministic fallback sorting."""
    match = re.search(r"frame[_-]?(\d+)", path.stem, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    digits = re.findall(r"\d+", path.stem)
    return int(digits[0]) if digits else 0


def sort_segment_frames(frame_paths: Sequence[Path]) -> Tuple[List[Path], List[Optional[float]]]:
    """Sort frame paths chronologically by timestamp (when present) or frame index."""
    annotated = [
        (
            parse_timestamp_from_filename(p),
            parse_frame_index_from_filename(p),
            p.name,
            p,
        )
        for p in frame_paths
    ]
    has_all_ts = all(item[0] is not None for item in annotated)
    if has_all_ts:
        annotated.sort(key=lambda x: (x[0], x[1], x[2]))  # type: ignore[arg-type]
    else:
        annotated.sort(key=lambda x: (x[1], x[2]))
    return [x[3] for x in annotated], [x[0] for x in annotated]


def sample_uniform_frames(
    frame_paths: Sequence[Path],
    raw_timestamps_sec: Optional[Sequence[Optional[float]]] = None,
    num_frames: int = DEFAULT_NUM_FRAMES,
    default_clip_duration_sec: float = 3.5,
) -> Tuple[List[Path], List[float]]:
    """Sample exactly `num_frames` uniformly spaced frames and relative timestamps.

    If the segment has fewer than `num_frames` source frames, nearest-neighbor
    uniform resampling repeats boundary/interior frames so every output clip has
    exact temporal length T = `num_frames`.

    Relative timestamps always start at 0.0s and are monotonically non-decreasing.
    When source filenames lack distinct timestamps, uniform timestamps spanning
    `[0.0, default_clip_duration_sec]` (e.g., 0.0s..3.5s in 0.5s increments for T=8)
    are assigned.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if len(frame_paths) == 0:
        raise ValueError("Cannot sample frames from an empty segment.")

    n = len(frame_paths)
    if n == 1:
        indices = [0] * num_frames
    else:
        raw_idx = np.linspace(0, n - 1, num_frames)
        indices = [int(round(float(i))) for i in raw_idx]
        indices = [max(0, min(n - 1, idx)) for idx in indices]

    sampled_paths = [Path(frame_paths[i]) for i in indices]

    use_real_ts = (
        raw_timestamps_sec is not None
        and len(raw_timestamps_sec) == n
        and all(raw_timestamps_sec[i] is not None for i in indices)
    )
    if use_real_ts and raw_timestamps_sec is not None:
        selected_ts = [float(raw_timestamps_sec[i]) for i in indices]  # type: ignore[arg-type]
        span = selected_ts[-1] - selected_ts[0]
        if span > 1e-3:
            t0 = selected_ts[0]
            rel_ts = [round(t - t0, 2) for t in selected_ts]
            return sampled_paths, rel_ts

    # Clean fallback: uniform timestamps from 0.0s to default_clip_duration_sec (3.5s)
    if num_frames == 1:
        return sampled_paths, [0.0]
    grid = np.linspace(0.0, default_clip_duration_sec, num_frames)
    return sampled_paths, [round(float(t), 2) for t in grid]


def _extract_description_text(desc_obj: Any) -> str:
    """Normalize a step description string OR structured dict (`{action, tools, fasteners, parts}`)."""
    if isinstance(desc_obj, str):
        return desc_obj.strip()
    if isinstance(desc_obj, dict):
        action = str(desc_obj.get("action") or "").strip()
        tools = str(desc_obj.get("tools") or "").strip()
        fasteners = str(desc_obj.get("fasteners") or "").strip()
        parts = str(desc_obj.get("parts") or "").strip()

        # Keep concise action as primary text; append positive tool/fastener cues only
        pieces: List[str] = []
        if action:
            pieces.append(action)
        neg_prefixes = ("none", "no tool", "no fastener", "not shown", "n/a")
        if tools and not tools.lower().startswith(neg_prefixes):
            pieces.append(f"Tools: {tools}")
        if fasteners and not fasteners.lower().startswith(neg_prefixes):
            pieces.append(f"Fasteners: {fasteners}")
        if not pieces and parts:
            pieces.append(parts)
        return " ".join(pieces).strip()
    return ""


def infer_canonical_step(
    description: str,
    step_num: int,
    product: str,
    label_mode: str = "canonical",
) -> Tuple[str, str, bool, str]:
    """Map raw assembly step description & metadata to structured JSON fields."""
    desc_clean = re.sub(r"\s+", " ", (description or "").strip())
    # Split off appended Tools:/Fasteners: cues so the summary stays a crisp 1-sentence action
    action_only = re.split(r"\s+(?:Tools|Fasteners):\s+", desc_clean, maxsplit=1)[0].strip()
    desc_lower = desc_clean.lower()
    action_lower = action_only.lower()

    matched_label: Optional[str] = None
    matched_phase: Optional[str] = None

    def _matches_any(text: str, keywords: Sequence[str]) -> bool:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", text):
                return True
        return False

    # Pass 1: Match strictly on primary action text first (avoids false hits from background parts)
    for canonical_label, phase, keywords in CANONICAL_STEP_RULES:
        if _matches_any(action_lower, keywords):
            matched_label = canonical_label
            matched_phase = phase
            break

    # Pass 2: Fall back to positive tool/fastener cues if action verb was generic
    if matched_label is None:
        for canonical_label, phase, keywords in CANONICAL_STEP_RULES:
            if _matches_any(desc_lower, keywords):
                matched_label = canonical_label
                matched_phase = phase
                break

    if matched_label is None:
        matched_label, matched_phase = "align_panel", "subassembly"

    step_label = (
        matched_label
        if label_mode == "canonical"
        else f"{re.sub(r'[^a-z0-9]+', '_', product.lower()).strip('_')}_step_{step_num}"
    )

    # Hands are active during manual assembly unless explicitly idle/empty
    idle_cues = ("no hands", "empty workstation", "idle", "no worker")
    hands_active = not any(cue in desc_lower for cue in idle_cues)

    summary_src = action_only or desc_clean
    if summary_src:
        # Keep summary concise (<= 12 words) so SFT loss focuses on step_label discrimination
        first_sentence = re.split(r"(?<=[.!?])\s+", summary_src, maxsplit=1)[0].strip()
        words = first_sentence.split()
        if len(words) > 12:
            summary = " ".join(words[:12]).rstrip(".,;:") + "."
        else:
            summary = first_sentence if first_sentence.endswith(".") else first_sentence + "."
    else:
        human_step = matched_label.replace("_", " ")
        summary = f"Worker performs {human_step} during {product} step {step_num}."

    return step_label, matched_phase or "subassembly", hands_active, summary


def load_step_descriptions(dataset_dir: Path) -> Dict[Tuple[str, int], str]:
    """Load `step_descriptions.json` with resilient parsing across str & nested-dict schemas."""
    desc_file = dataset_dir / "step_descriptions.json"
    if not desc_file.exists():
        return {}

    try:
        raw = json.loads(desc_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    lookup: Dict[Tuple[str, int], str] = {}

    def _register(product_key: str, step_val: Any, text_obj: Any) -> None:
        text = _extract_description_text(text_obj)
        if not text:
            return
        step_match = re.search(r"(\d+)", str(step_val))
        if not step_match:
            return
        prod_norm = product_key.strip().lower()
        step_int = int(step_match.group(1))
        lookup[(prod_norm, step_int)] = text

    if isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict):
                if "description" in val or "text" in val or "action" in val:
                    text_obj = val.get("description") or val.get("text") or val
                    parts = [p for p in re.split(r"[/\\:]", str(key)) if p]
                    if len(parts) >= 2:
                        _register(parts[-2], parts[-1], text_obj)
                    elif "product" in val and ("step_id" in val or "step" in val):
                        _register(
                            str(val["product"]),
                            val.get("step_id", val.get("step")),
                            text_obj,
                        )
                else:
                    for sub_k, sub_v in val.items():
                        if isinstance(sub_v, str):
                            _register(str(key), sub_k, sub_v)
                        elif isinstance(sub_v, dict):
                            if "action" in sub_v or "description" in sub_v:
                                _register(str(key), sub_k, sub_v.get("description", sub_v))
                            else:
                                for step_k, step_text in sub_v.items():
                                    _register(str(sub_k), step_k, step_text)
            elif isinstance(val, str):
                parts = [p for p in re.split(r"[/\\:]", str(key)) if p]
                if len(parts) >= 2:
                    _register(parts[-2], parts[-1], val)
                else:
                    m = re.match(r"(.+?)[_-]step[_-]?(\d+)", str(key), flags=re.IGNORECASE)
                    if m:
                        _register(m.group(1), m.group(2), val)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            product = item.get("product") or item.get("item") or ""
            step_val = item.get("step_id", item.get("step", item.get("step_num")))
            text_obj = item.get("description") or item.get("text") or item.get("summary")
            if product and step_val is not None and text_obj is not None:
                _register(str(product), step_val, text_obj)

    return lookup


def discover_segments_from_dataset(dataset_dir: Path) -> List[RawStepSegment]:
    """Discover sequential assembly video step segments from `Ryenhails/ikea-bench`.

    Primary source: `qa_frames/{category}/{product}/step{i}/{video_id}/frame_*.jpg`.
    Fallback source: `qa_benchmark.json` entries containing `video_frames`.
    """
    descriptions = load_step_descriptions(dataset_dir)
    segments: List[RawStepSegment] = []

    qa_frames_dir = dataset_dir / "qa_frames"
    if qa_frames_dir.exists() and qa_frames_dir.is_dir():
        grouped: Dict[Tuple[str, str, int, str], List[Path]] = defaultdict(list)
        for img_path in sorted(qa_frames_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel_parts = img_path.relative_to(qa_frames_dir).parts
            # Expected: category / product / stepN / video_id / frame.jpg
            if len(rel_parts) >= 5:
                category, product, step_part, video_id = rel_parts[0], rel_parts[1], rel_parts[2], rel_parts[3]
            elif len(rel_parts) == 4:
                category, product, step_part, video_id = "Furniture", rel_parts[0], rel_parts[1], rel_parts[2]
            else:
                continue
            step_match = re.search(r"(\d+)", step_part)
            step_num = int(step_match.group(1)) if step_match else 1
            grouped[(category, product, step_num, video_id)].append(img_path)

        for (category, product, step_num, video_id), paths in sorted(grouped.items()):
            sorted_paths, raw_ts = sort_segment_frames(paths)
            raw_desc = descriptions.get((product.lower(), step_num), "")
            seg_id = f"{category}_{product}_step{step_num}_{video_id}"
            segments.append(
                RawStepSegment(
                    segment_id=seg_id,
                    video_id=video_id,
                    category=category,
                    product=product,
                    step_num=step_num,
                    frame_paths=sorted_paths,
                    raw_timestamps_sec=raw_ts,
                    raw_description=raw_desc,
                )
            )

    if segments:
        return segments

    # Fallback: parse `qa_benchmark.json` if `qa_frames/` hierarchy was absent
    qa_json_path = dataset_dir / "qa_benchmark.json"
    if qa_json_path.exists():
        qa_entries = json.loads(qa_json_path.read_text(encoding="utf-8"))
        if isinstance(qa_entries, dict):
            qa_entries = qa_entries.get("questions") or qa_entries.get("data") or []
        grouped_json: Dict[Tuple[str, str, int, str], List[Path]] = defaultdict(list)
        for entry in qa_entries:
            if not isinstance(entry, dict):
                continue
            vframes = entry.get("video_frames") or []
            if not vframes:
                continue
            category = str(entry.get("category", "Furniture"))
            product = str(entry.get("product", "unknown"))
            step_num = int(entry.get("answer_step_id") or 1)
            for rel_frame in vframes:
                fp = dataset_dir / str(rel_frame)
                if not fp.exists():
                    continue
                video_id = fp.parent.name
                grouped_json[(category, product, step_num, video_id)].append(fp)

        for (category, product, step_num, video_id), paths in sorted(grouped_json.items()):
            unique_paths = sorted(set(paths))
            sorted_paths, raw_ts = sort_segment_frames(unique_paths)
            raw_desc = descriptions.get((product.lower(), step_num), "")
            seg_id = f"{category}_{product}_step{step_num}_{video_id}"
            segments.append(
                RawStepSegment(
                    segment_id=seg_id,
                    video_id=video_id,
                    category=category,
                    product=product,
                    step_num=step_num,
                    frame_paths=sorted_paths,
                    raw_timestamps_sec=raw_ts,
                    raw_description=raw_desc,
                )
            )

    return segments


def download_ikea_bench(
    raw_dir: Path,
    force_download: bool = False,
    include_manual_imgs: bool = True,
) -> Path:
    """Download `Ryenhails/ikea-bench` via huggingface_hub.snapshot_download.

    Uses a `.download_complete` sentinel so interrupted downloads automatically
    resume from the last completed file. Downloads `manual_img/**` too when
    `include_manual_imgs=True` so official IKEA-Bench T1–T4 / D1–D2 evaluation
    can run directly on the same local dataset directory.
    """
    sentinel_name = ".download_complete_full" if include_manual_imgs else ".download_complete"
    sentinel = raw_dir / sentinel_name
    if sentinel.exists() and not force_download:
        return raw_dir

    import os
    from huggingface_hub import snapshot_download

    # Disable multi-thousand-line tqdm progress bars that freeze Colab browser tabs
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    raw_dir.mkdir(parents=True, exist_ok=True)
    patterns = ["qa_frames/**", "step_descriptions.json", "qa_benchmark.json"]
    if include_manual_imgs:
        patterns.append("manual_img/**")

    print(f"[data] Downloading {DATASET_REPO_ID} quietly (include_manual_imgs={include_manual_imgs})...")
    snapshot_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=patterns,
        max_workers=16,
    )
    sentinel.write_text("ok\n", encoding="utf-8")
    print(f"[data] Download complete -> {raw_dir}")
    return raw_dir


def generate_synthetic_ikea_dataset(
    raw_dir: Path,
    num_videos: int = 6,
    frames_per_segment: int = 10,
    seed: int = 42,
    image_size: Tuple[int, int] = (320, 240),
) -> Path:
    """Generate a realistic synthetic `ikea-bench`-structured dataset for CPU dry-runs.

    Creates `qa_frames/{Category}/{product}/step{i}/{video_id}/frame_XX_tYY.Ys.jpg`
    plus `step_descriptions.json` with visually similar look-alike step pairs.
    """
    rng = random.Random(seed)
    qa_frames_root = raw_dir / "qa_frames"
    qa_frames_root.mkdir(parents=True, exist_ok=True)

    products = [
        ("Bench", "tjusig"),
        ("Chair", "stefan"),
        ("Table", "lack"),
    ]
    step_descriptions: Dict[str, Dict[str, str]] = defaultdict(dict)

    for v_idx in range(num_videos):
        category, product = products[v_idx % len(products)]
        video_id = f"vid_synth_{v_idx:03d}"
        # Assign 3-4 steps per synthetic video so all 8 profiles are well represented
        num_steps = min(4, len(SYNTHETIC_STEP_PROFILES))
        offset = (v_idx * 2) % len(SYNTHETIC_STEP_PROFILES)
        chosen_indices = [
            (offset + s) % len(SYNTHETIC_STEP_PROFILES) for s in range(num_steps)
        ]

        t_cursor = 5.0
        for local_step_idx, prof_idx in enumerate(chosen_indices, start=1):
            profile = SYNTHETIC_STEP_PROFILES[prof_idx]
            step_num = prof_idx + 1
            step_descriptions[product][f"step_{step_num}"] = profile["summary"]

            seg_dir = qa_frames_root / category / product / f"step{step_num}" / video_id
            seg_dir.mkdir(parents=True, exist_ok=True)

            w, h = image_size
            base_r, base_g, base_b = profile["base_rgb"]
            acc_r, acc_g, acc_b = profile["accent_rgb"]

            for f_idx in range(frames_per_segment):
                ts = round(t_cursor + f_idx * 0.45, 1)
                img = Image.new("RGB", (w, h), (base_r, base_g, base_b))
                draw = ImageDraw.Draw(img)

                # Workbench surface
                draw.rectangle([0, int(h * 0.55), w, h], fill=(110, 95, 80))

                # Moving "worker torso" + "hand" region across frames
                shift_x = int(rng.randint(-4, 4) + f_idx * 3)
                shift_y = int(rng.randint(-3, 3))
                draw.rectangle(
                    [45 + shift_x, 25 + shift_y, 135 + shift_x, 165 + shift_y],
                    fill=(70, 90, 125),
                    outline=(40, 50, 70),
                )
                # Hand bounding region near workstation center
                hx = 130 + shift_x
                hy = 115 + shift_y
                draw.ellipse([hx, hy, hx + 32, hy + 24], fill=(224, 172, 138))

                # Step-specific assembly part visual signature
                shape = profile["shape"]
                if shape == "small_pin":
                    draw.rectangle(
                        [150, 118, 255, 165],
                        fill=(acc_r, acc_g, acc_b),
                        outline=(60, 50, 40),
                    )
                    draw.rectangle([hx + 20, hy + 6, hx + 46, hy + 16], fill=(90, 75, 55))
                elif shape == "wide_board":
                    draw.rectangle(
                        [85, 125, 290, 185],
                        fill=(acc_r, acc_g, acc_b),
                        outline=(75, 75, 80),
                    )
                elif shape == "vertical_post":
                    draw.rectangle(
                        [165, 65, 205, 210],
                        fill=(acc_r, acc_g, acc_b),
                        outline=(45, 50, 48),
                    )
                else:
                    draw.rectangle(
                        [95, 70, 275, 205],
                        outline=(acc_r, acc_g, acc_b),
                        width=8,
                    )

                frame_name = f"frame_{f_idx:02d}_t{ts:.1f}s.jpg"
                img.save(seg_dir / frame_name, quality=85)

            t_cursor += frames_per_segment * 0.45 + 2.0

    (raw_dir / "step_descriptions.json").write_text(
        json.dumps(step_descriptions, indent=2),
        encoding="utf-8",
    )
    return raw_dir


def split_video_ids(
    video_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assign unique assembly video IDs to train/val/test splits.

    Guarantees zero overlap of `video_id` across splits (preventing frame leakage).
    """
    unique_ids = sorted(set(video_ids))
    if not unique_ids:
        return {}

    rng = random.Random(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 1:
        return {shuffled[0]: "train"}
    if n == 2:
        return {shuffled[0]: "train", shuffled[1]: "test"}

    n_val = max(1, int(round(n * val_ratio)))
    n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test

    assignment: Dict[str, str] = {}
    for vid in shuffled[:n_train]:
        assignment[vid] = "train"
    for vid in shuffled[n_train : n_train + n_val]:
        assignment[vid] = "val"
    for vid in shuffled[n_train + n_val :]:
        assignment[vid] = "test"
    return assignment


def _compute_frame_visual_descriptor(frame_path: Path) -> np.ndarray:
    """Compute a fast, lightweight CPU color + spatial-gradient histogram descriptor."""
    with Image.open(frame_path) as img:
        rgb = np.asarray(img.convert("RGB").resize((64, 48)), dtype=np.float32) / 255.0

    # 3x8 RGB histograms = 24 dims
    hist_parts = []
    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=8, range=(0.0, 1.0))
        hist_parts.append(h.astype(np.float32))

    # Grayscale gradient magnitude & spatial quadrants = 16 dims
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.sqrt(gx * gx + gy * gy)
    grad_hist, _ = np.histogram(grad, bins=8, range=(0.0, 1.0))

    # 2x2 spatial mean luminance + color stats = 8 dims
    mid_y, mid_x = gray.shape[0] // 2, gray.shape[1] // 2
    quad_means = np.array(
        [
            gray[:mid_y, :mid_x].mean(),
            gray[:mid_y, mid_x:].mean(),
            gray[mid_y:, :mid_x].mean(),
            gray[mid_y:, mid_x:].mean(),
            rgb[:, :, 0].mean(),
            rgb[:, :, 1].mean(),
            rgb[:, :, 2].mean(),
            grad.mean(),
        ],
        dtype=np.float32,
    )

    feat = np.concatenate(hist_parts + [grad_hist.astype(np.float32), quad_means])
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-8 else feat


def _lexical_similarity(texts_a: Sequence[str], texts_b: Sequence[str]) -> float:
    """Compute Jaccard similarity over informative assembly action tokens."""
    stopwords = {
        "the", "and", "into", "onto", "with", "from", "worker", "frame",
        "step", "during", "for", "that", "this", "using", "performs",
    }

    def _tokenize(texts: Sequence[str]) -> set[str]:
        toks: set[str] = set()
        for t in texts:
            for tok in re.findall(r"[a-z]+", t.lower()):
                if len(tok) > 2 and tok not in stopwords:
                    toks.add(tok)
        return toks

    a = _tokenize(texts_a)
    b = _tokenize(texts_b)
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def identify_lookalike_step_pairs(
    clips: Sequence[Dict[str, Any]],
    top_k: int = 4,
    max_frames_per_class: int = 16,
) -> List[Dict[str, Any]]:
    """Identify the top-K most visually & procedurally similar ("look-alike") step pairs."""
    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for clip in clips:
        by_label[clip["target"]["step_label"]].append(clip)

    labels = sorted(by_label.keys())
    if len(labels) < 2:
        return []

    class_visual: Dict[str, np.ndarray] = {}
    class_texts: Dict[str, List[str]] = {}

    for label in labels:
        label_clips = by_label[label]
        class_texts[label] = [
            f"{label.replace('_', ' ')} {c['target']['summary']}" for c in label_clips
        ]
        descriptors: List[np.ndarray] = []
        for clip in label_clips:
            mid_idx = len(clip["frame_paths"]) // 2
            candidate_frames = [clip["frame_paths"][0], clip["frame_paths"][mid_idx]]
            for fp in candidate_frames:
                if len(descriptors) >= max_frames_per_class:
                    break
                p = Path(fp)
                if p.exists():
                    descriptors.append(_compute_frame_visual_descriptor(p))
            if len(descriptors) >= max_frames_per_class:
                break

        if descriptors:
            centroid = np.mean(np.stack(descriptors, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            class_visual[label] = centroid / norm if norm > 1e-8 else centroid
        else:
            class_visual[label] = np.zeros(40, dtype=np.float32)

    scored_pairs: List[Dict[str, Any]] = []
    for label_a, label_b in itertools.combinations(labels, 2):
        va, vb = class_visual[label_a], class_visual[label_b]
        vis_sim = float(np.clip(np.dot(va, vb), 0.0, 1.0))
        lex_sim = _lexical_similarity(class_texts[label_a], class_texts[label_b])
        combined = round(0.80 * vis_sim + 0.20 * lex_sim, 4)
        scored_pairs.append(
            {
                "pair": [label_a, label_b],
                "visual_similarity": round(vis_sim, 4),
                "lexical_similarity": round(lex_sim, 4),
                "combined_similarity": combined,
                "reason": (
                    f"High workstation visual similarity ({vis_sim:.3f}) between "
                    f"'{label_a}' and '{label_b}'."
                ),
            }
        )

    scored_pairs.sort(key=lambda x: x["combined_similarity"], reverse=True)
    return scored_pairs[:top_k]


def balance_train_records(
    train_records: Sequence[Dict[str, Any]],
    seed: int = 42,
    max_oversample_factor: int = 4,
) -> List[Dict[str, Any]]:
    """Class-balanced oversampling on the TRAIN split only (zero leakage to val/test).

    Upsamples minority classes up to `min(max_class_count, count * max_oversample_factor)`
    while preserving `source_clip_id` so ROI tracking reuses cached crops on disk.
    """
    if len(train_records) < 2:
        return list(train_records)

    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in train_records:
        by_label[rec["target"]["step_label"]].append(rec)

    if len(by_label) < 2:
        return list(train_records)

    max_count = max(len(v) for v in by_label.values())
    rng = random.Random(seed)
    balanced: List[Dict[str, Any]] = []

    for label in sorted(by_label.keys()):
        group = list(by_label[label])
        target_count = min(max_count, len(group) * max_oversample_factor)
        for idx in range(target_count):
            base_rec = group[idx % len(group)]
            copy_rec = dict(base_rec)
            copy_rec["source_clip_id"] = base_rec.get("source_clip_id", base_rec["clip_id"])
            if idx >= len(group):
                copy_rec["clip_id"] = f"{copy_rec['source_clip_id']}__os{idx // len(group)}"
                copy_rec["is_oversampled"] = True
            else:
                copy_rec["is_oversampled"] = False
            balanced.append(copy_rec)

    rng.shuffle(balanced)
    return balanced


def build_assembly_dataset(
    raw_dir: Path,
    output_dir: Path,
    num_frames: int = DEFAULT_NUM_FRAMES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_samples: Optional[int] = None,
    label_mode: str = "canonical",
    seed: int = 42,
    top_lookalike_pairs: int = 4,
    balance_train: bool = True,
) -> Dict[str, Any]:
    """Build temporal clips, video-ID splits, look-alike tags, and Qwen3-VL JSONL files."""
    segments = discover_segments_from_dataset(raw_dir)
    if not segments:
        raise RuntimeError(f"No assembly video frame segments discovered under {raw_dir}.")

    if max_samples is not None and max_samples > 0:
        # Select segments spanning multiple video IDs when capping with --max-samples
        by_vid: Dict[str, List[RawStepSegment]] = defaultdict(list)
        for seg in segments:
            by_vid[seg.video_id].append(seg)
        vids = sorted(by_vid.keys())
        selected: List[RawStepSegment] = []
        round_idx = 0
        while len(selected) < max_samples:
            added_any = False
            for vid in vids:
                if round_idx < len(by_vid[vid]):
                    selected.append(by_vid[vid][round_idx])
                    added_any = True
                    if len(selected) >= max_samples:
                        break
            if not added_any:
                break
            round_idx += 1
        segments = selected

    # First pass: create structured clip records
    clips: List[Dict[str, Any]] = []
    for seg in segments:
        sampled_paths, rel_timestamps = sample_uniform_frames(
            frame_paths=seg.frame_paths,
            raw_timestamps_sec=seg.raw_timestamps_sec,
            num_frames=num_frames,
        )
        step_label, phase, hands_active, summary = infer_canonical_step(
            description=seg.raw_description,
            step_num=seg.step_num,
            product=seg.product,
            label_mode=label_mode,
        )
        target = {
            "step_label": step_label,
            "phase": phase,
            "hands_active": hands_active,
            "summary": summary,
        }
        clips.append(
            {
                "clip_id": seg.segment_id,
                "video_id": seg.video_id,
                "category": seg.category,
                "product": seg.product,
                "raw_step_num": seg.step_num,
                "num_source_frames": len(seg.frame_paths),
                "frame_paths": [p.resolve().as_posix() for p in sampled_paths],
                "timestamps_sec": rel_timestamps,
                "target": target,
            }
        )

    # Identify top-K visually similar look-alike step pairs & tag each clip
    lookalike_pairs = identify_lookalike_step_pairs(clips, top_k=top_lookalike_pairs)
    partner_map: Dict[str, List[str]] = defaultdict(list)
    for item in lookalike_pairs:
        a, b = item["pair"]
        if b not in partner_map[a]:
            partner_map[a].append(b)
        if a not in partner_map[b]:
            partner_map[b].append(a)

    observed_labels = sorted({c["target"]["step_label"] for c in clips})
    allowed_labels = (
        list(CANONICAL_STEP_LABELS) if label_mode == "canonical" else observed_labels
    )

    # Video-ID grouped split (zero frame leakage)
    video_split_map = split_video_ids([c["video_id"] for c in clips], seed=seed)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for clip in clips:
        label = clip["target"]["step_label"]
        partners = sorted(partner_map.get(label, []))
        clip["is_lookalike_step"] = len(partners) > 0
        clip["lookalike_partners"] = partners
        clip["split"] = video_split_map[clip["video_id"]]

        messages = format_qwen3_vl_conversation(
            frame_paths=clip["frame_paths"],
            timestamps_sec=clip["timestamps_sec"],
            target=clip["target"],
            allowed_labels=allowed_labels,
            max_pixels=max_pixels,
        )
        validate_qwen3_vl_conversation(
            messages=messages,
            expected_frame_paths=clip["frame_paths"],
            expected_num_frames=num_frames,
            max_pixels_limit=max_pixels,
            require_assistant=True,
        )
        clip["messages"] = messages
        clip["source_clip_id"] = clip["clip_id"]
        splits[clip["split"]].append(clip)

    raw_train_count = len(splits["train"])
    if balance_train and max_samples is None and len(splits["train"]) >= 6:
        splits["train"] = balance_train_records(splits["train"], seed=seed)

    # Persist prepared artifacts
    prepared_dir = output_dir / "prepared_data"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_records in splits.items():
        out_path = prepared_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in split_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    videos_by_split = {
        split_name: sorted({r["video_id"] for r in split_records})
        for split_name, split_records in splits.items()
    }
    label_counts: Dict[str, int] = defaultdict(int)
    for rec in clips:
        label_counts[rec["target"]["step_label"]] += 1

    train_label_counts: Dict[str, int] = defaultdict(int)
    for rec in splits["train"]:
        train_label_counts[rec["target"]["step_label"]] += 1

    metadata: Dict[str, Any] = {
        "dataset_repo_id": DATASET_REPO_ID,
        "raw_dir": raw_dir.resolve().as_posix(),
        "prepared_dir": prepared_dir.resolve().as_posix(),
        "num_frames_per_clip": num_frames,
        "max_pixels": max_pixels,
        "label_mode": label_mode,
        "seed": seed,
        "balance_train": bool(balance_train and max_samples is None),
        "raw_train_clips": raw_train_count,
        "total_clips": len(clips),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "videos_by_split": videos_by_split,
        "label_vocabulary": allowed_labels,
        "observed_label_counts": dict(sorted(label_counts.items())),
        "train_label_counts": dict(sorted(train_label_counts.items())),
        "lookalike_pairs": lookalike_pairs,
    }
    (prepared_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Ryenhails/ikea-bench and build 8-frame Qwen3-VL assembly clips."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_default_output_dir(),
        help="Root output directory for raw data and prepared JSONL artifacts.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional existing local path to Ryenhails/ikea-bench (skips download if populated).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=DEFAULT_NUM_FRAMES,
        help="Uniform number of frames sampled per assembly step clip (default: 8).",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=DEFAULT_MAX_PIXELS,
        help="Per-frame visual pixel cap for Qwen3-VL (default: 256 * 32 * 32 = 262144).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of clips to build (e.g. 8 for CPU smoke tests).",
    )
    parser.add_argument(
        "--label-mode",
        choices=("canonical", "product_step"),
        default="canonical",
        help="Use canonical shop-floor action labels (default) or product-specific step IDs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic video-ID train/val/test split.",
    )
    parser.add_argument(
        "--no-balance-train",
        action="store_true",
        help="Disable class-balanced oversampling on train split.",
    )
    parser.add_argument(
        "--skip-manual-imgs",
        action="store_true",
        help="Skip downloading manual_img/ diagrams (only needed for official IKEA-Bench MCQ eval).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download from Hugging Face Hub even if local data exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic local assembly frames on CPU without downloading from HF Hub.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        raw_dir = output_dir / "synthetic_raw"
        num_videos = 6
        if args.max_samples is not None and args.max_samples < 6:
            num_videos = max(3, args.max_samples)
        print(f"[dry-run] Generating synthetic ikea-bench dataset in {raw_dir}...")
        generate_synthetic_ikea_dataset(raw_dir=raw_dir, num_videos=num_videos, seed=args.seed)
    else:
        raw_dir = Path(args.dataset_dir) if args.dataset_dir else output_dir / "raw_ikea_bench"
        print(f"[data] Ensuring {DATASET_REPO_ID} is available at {raw_dir}...")
        download_ikea_bench(
            raw_dir=raw_dir,
            force_download=args.force_download,
            include_manual_imgs=not args.skip_manual_imgs,
        )

    metadata = build_assembly_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        num_frames=args.num_frames,
        max_pixels=args.max_pixels,
        max_samples=args.max_samples,
        label_mode=args.label_mode,
        seed=args.seed,
        balance_train=not args.no_balance_train,
    )

    print("[done] Prepared assembly dataset successfully.")
    print(f"  Output directory : {metadata['prepared_dir']}")
    print(f"  Total clips      : {metadata['total_clips']}")
    print(f"  Split counts     : {metadata['split_counts']}")
    print(f"  Videos per split : {metadata['videos_by_split']}")
    print("  Top look-alike step pairs:")
    for pair_info in metadata["lookalike_pairs"]:
        a, b = pair_info["pair"]
        print(
            f"    - {a} <-> {b} "
            f"(combined={pair_info['combined_similarity']:.3f}, "
            f"visual={pair_info['visual_similarity']:.3f})"
        )


if __name__ == "__main__":
    main()
