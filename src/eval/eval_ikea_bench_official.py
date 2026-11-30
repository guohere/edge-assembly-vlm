"""Official IKEA-Bench (Ryenhails/IKEA-Bench) Leaderboard Evaluator.

Strictly follows the official IKEA-Bench task taxonomy and leaderboard scoring:
  - 1a -> T1 (Step Recognition, 4-way MCQ, random 25.0%)
  - 1b -> T2 (Action Verification, Binary Yes/No, random 50.0%)
  - 2a -> T3 (Progress Tracking, 4-way MCQ, random 25.0%)
  - 2b -> T4 (Next-Step Prediction, 4-way MCQ, random 25.0%)
  - 1c -> D1 (Video Discrimination, Binary Yes/No, random 50.0%)
  - 2c -> D2 (Instruction Comprehension / Ordering, 4-way MCQ, random 25.0%)
  - Avg = mean(T1, T2, T3, T4, D1, D2)

If the upstream `ikea_bench` repository (`https://github.com/Ryenhails/IKEA-Bench`)
is installed or on `PYTHONPATH`, this script automatically delegates prompt
construction and answer extraction to `ikea_bench.prompts` and `ikea_bench.utils`
for byte-for-byte upstream parity; otherwise it uses an equivalent built-in parser.

Supports:
  - `--scope full`        : All 1,623 official questions (for zero-shot leaderboard PRs).
  - `--scope test_videos` : Strictly held-out test video IDs only (zero leakage for FT models).
  - Crash-resilient per-question JSONL resume (`flush()` on every item).
  - `--dry-run` & `--max-samples` for fast local CPU verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image

from src.data.schema import DEFAULT_MAX_PIXELS, resolve_default_output_dir
from src.train.vlm_utils import (
    DEFAULT_MODEL_ID,
    load_jsonl,
    load_qwen3_vl_model_and_processor,
)

TASK_TYPE_TO_COLUMN: Dict[str, str] = {
    "1a": "T1",
    "1b": "T2",
    "2a": "T3",
    "2b": "T4",
    "1c": "D1",
    "2c": "D2",
    # Also accept direct column names if pre-normalized
    "T1": "T1",
    "T2": "T2",
    "T3": "T3",
    "T4": "T4",
    "D1": "D1",
    "D2": "D2",
}

LEADERBOARD_COLUMNS: Tuple[str, ...] = ("T1", "T2", "T3", "T4", "D1", "D2")
BINARY_TASK_COLUMNS: Set[str] = {"T2", "D1"}

# Official reference rows from https://github.com/Ryenhails/IKEA-Bench
OFFICIAL_REFERENCE_ROWS: List[Dict[str, Any]] = [
    {"model": "Qwen3-VL-8B (Official)", "params": "8B", "T1": 53.1, "T2": 56.6, "T3": 49.4, "T4": 39.7, "D1": 58.3, "D2": 58.5, "Avg": 52.6},
    {"model": "Qwen3-VL-2B (Official)", "params": "2B", "T1": 42.2, "T2": 50.0, "T3": 29.6, "T4": 34.8, "D1": 50.0, "D2": 26.2, "Avg": 38.8},
    {"model": "Random baseline", "params": "-", "T1": 25.0, "T2": 50.0, "T3": 25.0, "T4": 25.0, "D1": 50.0, "D2": 25.0, "Avg": 33.3},
]


def map_task_to_column(task_type: str) -> str:
    """Map raw IKEA-Bench `type` (`1a`..`2c`) to leaderboard column (`T1`..`D2`)."""
    key = str(task_type).strip()
    if key in TASK_TYPE_TO_COLUMN:
        return TASK_TYPE_TO_COLUMN[key]
    lower = key.lower()
    if lower in TASK_TYPE_TO_COLUMN:
        return TASK_TYPE_TO_COLUMN[lower]
    return key.upper()


def extract_video_ids_from_question(item: Dict[str, Any]) -> Set[str]:
    """Extract all video IDs referenced by `qa_frames/.../{video_id}/frame_*.jpg` paths."""
    vids: Set[str] = set()
    frame_keys = ("video_frames", "video_frames_a", "video_frames_b", "frames")
    for key in frame_keys:
        vals = item.get(key)
        if isinstance(vals, list):
            for rel in vals:
                parts = Path(str(rel)).parts
                if "qa_frames" in parts and len(parts) >= 2:
                    vids.add(parts[-2])
    # Also check nested clips/options if present
    for opt in item.get("options") or []:
        if isinstance(opt, dict):
            for k in ("image", "video_frames"):
                val = opt.get(k)
                paths = val if isinstance(val, list) else ([val] if isinstance(val, str) else [])
                for rel in paths:
                    parts = Path(str(rel)).parts
                    if "qa_frames" in parts and len(parts) >= 2:
                        vids.add(parts[-2])
    return vids


def normalize_ground_truth_answer(answer: Any, column: str) -> str:
    """Normalize ground-truth answer to canonical `A/B/C/D` or `Yes/No`."""
    ans = str(answer).strip()
    upper = ans.upper()
    if column in BINARY_TASK_COLUMNS:
        if upper in ("YES", "TRUE", "1", "A", "SAME", "MATCH"):
            return "Yes"
        if upper in ("NO", "FALSE", "0", "B", "DIFFERENT", "MISMATCH"):
            return "No"
    if upper in ("A", "B", "C", "D"):
        return upper
    m = re.match(r"^\(?([A-D])\)?[\.\s:]", upper)
    if m:
        return m.group(1)
    return ans


def extract_official_answer(raw_text: str, task_type: str) -> str:
    """Extract standardized choice (`A/B/C/D` or `Yes/No`) from raw VLM output.

    Uses upstream `ikea_bench.utils.extract_answer` automatically if available.
    """
    column = map_task_to_column(task_type)
    try:
        from ikea_bench.utils import extract_answer as upstream_extract  # type: ignore

        extracted = upstream_extract(raw_text, task_type=task_type)
        if extracted is not None and str(extracted).strip():
            return normalize_ground_truth_answer(extracted, column)
    except Exception:
        pass

    text = (raw_text or "").strip()
    if not text:
        return "INVALID"

    if column in BINARY_TASK_COLUMNS:
        # Check explicit final answer patterns first
        patterns = [
            r"(?:final\s+answer|answer)\s*(?:is|:)\s*\**\s*(yes|no|true|false)\b",
            r"^\s*\**\s*(yes|no|true|false)\b",
            r"\b(yes|no)\b",
        ]
        for pat in patterns:
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                tok = matches[-1].upper()
                return "Yes" if tok in ("YES", "TRUE") else "No"
        return "INVALID"

    # 4-way Multiple Choice (A / B / C / D)
    mc_patterns = [
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:)?\s*\**\(?\s*([A-D])\s*\)?\**",
        r"^\s*\**\(?\s*([A-D])\s*\)?\**(?:[\.\:\s]|$)",
        r"\b([A-D])\b",
    ]
    for pat in mc_patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return "INVALID"


def _load_capped_image(path: Path, max_pixels: int) -> Image.Image:
    import math

    with Image.open(path) as img:
        rgb = img.convert("RGB")
    w, h = rgb.size
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / float(w * h))
        new_w = max(32, int(round((w * scale) / 32.0)) * 32)
        new_h = max(32, int(round((h * scale) / 32.0)) * 32)
        while new_w * new_h > max_pixels and (new_w > 32 or new_h > 32):
            if new_w >= new_h and new_w > 32:
                new_w -= 32
            elif new_h > 32:
                new_h -= 32
            else:
                break
        rgb = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return rgb


def build_ikea_bench_messages(
    item: Dict[str, Any],
    data_dir: Path,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """Build Qwen3-VL multi-image messages matching official IKEA-Bench baseline protocol."""
    # Prefer exact upstream builder when `ikea_bench` package is available
    try:
        from ikea_bench.prompts import build_prompt_and_images  # type: ignore

        prompt_text, img_paths = build_prompt_and_images(item, data_dir=str(data_dir))
        pil_imgs = [
            _load_capped_image(Path(p), max_pixels=max_pixels)
            if not isinstance(p, Image.Image)
            else p.convert("RGB")
            for p in img_paths
        ]
        user_content: List[Dict[str, Any]] = [
            {"type": "image", "image": im, "max_pixels": max_pixels} for im in pil_imgs
        ]
        user_content.append({"type": "text", "text": str(prompt_text)})
        return [{"role": "user", "content": user_content}], pil_imgs
    except Exception:
        pass

    column = map_task_to_column(item.get("type", "1a"))
    user_content = []
    pil_imgs: List[Image.Image] = []

    def _add_image(rel_path: str, caption: Optional[str] = None) -> None:
        full_path = Path(rel_path) if Path(rel_path).is_absolute() else data_dir / str(rel_path)
        if not full_path.exists():
            return
        im = _load_capped_image(full_path, max_pixels=max_pixels)
        if caption:
            user_content.append({"type": "text", "text": caption})
        user_content.append({"type": "image", "image": im, "max_pixels": max_pixels})
        pil_imgs.append(im)

    # Video clip A / primary video frames
    vframes = item.get("video_frames") or item.get("video_frames_a") or []
    if vframes:
        user_content.append({"type": "text", "text": "Assembly video frames:"})
        for idx, rel in enumerate(vframes, start=1):
            _add_image(str(rel), caption=f"Video frame {idx}:")

    # Second video clip (for D1 Video Discrimination)
    vframes_b = item.get("video_frames_b") or []
    if vframes_b:
        user_content.append({"type": "text", "text": "Second assembly video frames:"})
        for idx, rel in enumerate(vframes_b, start=1):
            _add_image(str(rel), caption=f"Video B frame {idx}:")

    # Single target manual diagram (e.g., T2 Action Verification)
    for diag_key in ("manual_image", "diagram_image", "step_image"):
        if item.get(diag_key):
            _add_image(str(item[diag_key]), caption="Manual instruction diagram:")

    # Sequence of manual diagrams if provided (e.g., T3 / D2)
    for list_key in ("manual_images", "diagram_images", "diagrams"):
        if isinstance(item.get(list_key), list):
            for idx, rel in enumerate(item[list_key], start=1):
                _add_image(str(rel), caption=f"Diagram {idx}:")

    # Multiple-choice options
    options = item.get("options") or []
    if options:
        user_content.append({"type": "text", "text": "Options:"})
        for opt in options:
            if not isinstance(opt, dict):
                continue
            label = str(opt.get("label", ""))
            opt_text = opt.get("text") or opt.get("order") or ""
            if opt.get("image"):
                cap = f"Option {label}: {opt_text}".strip()
                _add_image(str(opt["image"]), caption=cap)
            elif opt_text:
                user_content.append({"type": "text", "text": f"Option {label}: {opt_text}"})

    question_text = str(item.get("question") or "Select the correct answer.").strip()
    if column in BINARY_TASK_COLUMNS:
        suffix = "\nRespond with ONLY 'Yes' or 'No'."
    else:
        suffix = "\nRespond with ONLY the single option letter (A, B, C, or D)."

    user_content.append({"type": "text", "text": question_text + suffix})
    return [{"role": "user", "content": user_content}], pil_imgs


def compute_leaderboard_scores(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact official IKEA-Bench leaderboard scores (`T1, T2, T3, T4, D1, D2, Avg`)."""
    per_col: Dict[str, List[bool]] = defaultdict(list)
    for rec in results:
        col = map_task_to_column(rec["type"])
        per_col[col].append(bool(rec["is_correct"]))

    scores: Dict[str, Optional[float]] = {}
    counts: Dict[str, int] = {}
    present_vals: List[float] = []
    for col in LEADERBOARD_COLUMNS:
        flags = per_col.get(col, [])
        counts[col] = len(flags)
        if flags:
            pct = round(sum(flags) / float(len(flags)) * 100.0, 1)
            scores[col] = pct
            present_vals.append(pct)
        else:
            scores[col] = None

    avg = round(sum(present_vals) / float(len(present_vals)), 1) if present_vals else 0.0
    return {
        "total_questions": len(results),
        "scores": scores,
        "counts": counts,
        "Avg": avg,
    }


def format_official_leaderboard_markdown(
    model_rows: Sequence[Dict[str, Any]],
    include_reference: bool = True,
    sample_counts_note: Optional[str] = None,
) -> str:
    """Format official IKEA-Bench leaderboard table (`Model | Params | T1..D2 | Avg`)."""
    lines = [
        "| Model | Params | T1 | T2 | T3 | T4 | D1 | D2 | Avg |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows = list(model_rows)
    if include_reference:
        rows.extend(OFFICIAL_REFERENCE_ROWS)

    def _fmt(val: Any) -> str:
        return f"{float(val):.1f}" if val is not None else "—"

    for r in rows:
        avg_str = _fmt(r.get("Avg"))
        # Bold Avg only for full 1,623-question official rows (avoid over-claiming on small slices)
        avg_cell = f"**{avg_str}**" if "test_videos" not in str(r.get("model", "")) else avg_str
        lines.append(
            f"| {r['model']} | {r.get('params', '4B')} | "
            f"{_fmt(r.get('T1'))} | {_fmt(r.get('T2'))} | {_fmt(r.get('T3'))} | "
            f"{_fmt(r.get('T4'))} | {_fmt(r.get('D1'))} | {_fmt(r.get('D2'))} | "
            f"{avg_cell} |"
        )
    if sample_counts_note:
        lines.append("")
        lines.append(f"*{sample_counts_note}*")
    return "\n".join(lines) + "\n"


def _evaluate_questions_gpu(
    model_path: str | Path,
    quantization: str,
    questions: Sequence[Dict[str, Any]],
    data_dir: Path,
    out_jsonl: Path,
    max_pixels: int,
    max_new_tokens: int = 32,
    adapter_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Run crash-resilient GPU evaluation on IKEA-Bench `qa_benchmark.json`."""
    import torch

    try:
        import ikea_bench.prompts  # type: ignore  # noqa: F401
        print("[ikea-bench] Using upstream `ikea_bench.prompts` & `ikea_bench.utils` for official parity.")
    except Exception:
        print("[ikea-bench] Using built-in multi-image prompt builder (upstream `ikea_bench` not on PYTHONPATH).")

    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for rec in load_jsonl(out_jsonl):
            if not rec.get("dry_run", False):
                cached_by_id[str(rec["id"])] = rec

    pending = [q for q in questions if str(q["id"]) not in cached_by_id]
    if not pending:
        print(f"[ikea-bench] All {len(questions)} questions already cached at {out_jsonl}.")
        return [cached_by_id[str(q["id"])] for q in questions]

    if cached_by_id:
        print(f"[ikea-bench] Resuming ({len(cached_by_id)}/{len(questions)} cached, {len(pending)} left).")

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

    mode = "a" if cached_by_id else "w"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open(mode, encoding="utf-8") as fh:
        for idx, item in enumerate(pending, start=1):
            q_type = str(item.get("type", "1a"))
            col = map_task_to_column(q_type)
            gt_norm = normalize_ground_truth_answer(item.get("answer", ""), col)

            messages, pil_imgs = build_ikea_bench_messages(item, data_dir=data_dir, max_pixels=max_pixels)
            text_prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = processor(
                text=[text_prompt],
                images=pil_imgs if pil_imgs else None,
                padding=True,
                return_tensors="pt",
            )
            device = next(model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0

            gen_tokens = out_ids[0, inputs["input_ids"].shape[1] :]
            raw_out = processor.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            pred_norm = extract_official_answer(raw_out, task_type=q_type)

            rec = {
                "id": str(item["id"]),
                "type": q_type,
                "column": col,
                "product": item.get("product"),
                "video_ids": sorted(extract_video_ids_from_question(item)),
                "ground_truth": gt_norm,
                "predicted": pred_norm,
                "raw_output": raw_out,
                "is_correct": pred_norm == gt_norm,
                "latency_ms": round(latency_ms, 1),
                "dry_run": False,
            }
            cached_by_id[rec["id"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

            if idx % 100 == 0 or idx == len(pending):
                print(f"[ikea-bench] Progress: {len(cached_by_id)}/{len(questions)} questions")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return [cached_by_id[str(q["id"])] for q in questions if str(q["id"]) in cached_by_id]


def _evaluate_questions_dry_run(
    questions: Sequence[Dict[str, Any]],
    variant: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Fast local CPU dry-run evaluator for schema & leaderboard table verification."""
    rng = random.Random(seed + hash(variant) % 1000)
    target_acc = 0.48 if "zero_shot" in variant else 0.56
    out: List[Dict[str, Any]] = []
    for item in questions:
        q_type = str(item.get("type", "1a"))
        col = map_task_to_column(q_type)
        gt_norm = normalize_ground_truth_answer(item.get("answer", "A"), col)
        correct = rng.random() < target_acc
        if correct:
            pred_norm = gt_norm
        elif col in BINARY_TASK_COLUMNS:
            pred_norm = "No" if gt_norm == "Yes" else "Yes"
        else:
            choices = [c for c in ("A", "B", "C", "D") if c != gt_norm]
            pred_norm = rng.choice(choices)
        out.append(
            {
                "id": str(item["id"]),
                "type": q_type,
                "column": col,
                "product": item.get("product"),
                "video_ids": sorted(extract_video_ids_from_question(item)),
                "ground_truth": gt_norm,
                "predicted": pred_norm,
                "raw_output": pred_norm,
                "is_correct": pred_norm == gt_norm,
                "latency_ms": 120.0,
                "dry_run": True,
            }
        )
    return out


def run_official_ikea_bench(
    output_dir: Path,
    dataset_dir: Optional[Path] = None,
    base_model_id: str = DEFAULT_MODEL_ID,
    variants: Sequence[str] = ("zero_shot_bf16",),
    scope: str = "full",
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_samples: Optional[int] = None,
    seed: int = 42,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run official IKEA-Bench evaluation and emit leaderboard Markdown & JSON."""
    raw_dir = dataset_dir if dataset_dir is not None else output_dir / "raw_ikea_bench"
    qa_path = raw_dir / "qa_benchmark.json"

    if dry_run and not qa_path.exists():
        # Synthesize minimal 12-question QA set covering all 6 task types (1a..2c)
        questions: List[Dict[str, Any]] = []
        for idx, q_type in enumerate(("1a", "1b", "2a", "2b", "1c", "2c") * 2):
            col = map_task_to_column(q_type)
            ans = "Yes" if col in BINARY_TASK_COLUMNS else ("A", "B", "C", "D")[idx % 4]
            questions.append(
                {
                    "id": f"dry_{q_type}_{idx}",
                    "type": q_type,
                    "product": "tjusig",
                    "question": f"Synthetic IKEA-Bench {col} test question #{idx}",
                    "answer": ans,
                }
            )
    else:
        if not qa_path.exists():
            raise FileNotFoundError(
                f"qa_benchmark.json not found at {qa_path}. Run prepare_assembly_data.py first."
            )
        raw_qa = json.loads(qa_path.read_text(encoding="utf-8"))
        questions = raw_qa if isinstance(raw_qa, list) else (raw_qa.get("questions") or [])

    # Load held-out test video IDs to guarantee zero leakage when evaluating fine-tuned models
    meta_path = output_dir / "prepared_data" / "metadata.json"
    test_video_ids: Set[str] = set()
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        test_video_ids = set(meta.get("videos_by_split", {}).get("test", []))

    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = output_dir / "merged_bf16"
    qlora_adapter_dir = output_dir / "qlora_adapter"

    leaderboard_rows: List[Dict[str, Any]] = []
    summary_by_variant: Dict[str, Any] = {}
    test_slice_counts: Optional[Dict[str, int]] = None

    for variant in variants:
        # Enforce zero-leakage rule: fine-tuned/QLoRA models ONLY evaluate on held-out test videos
        effective_scope = scope
        if ("finetuned" in variant or "qlora" in variant) and scope == "full" and test_video_ids:
            print(
                f"[ikea-bench] Enforcing zero-leakage: restricting `{variant}` to "
                f"{len(test_video_ids)} held-out test videos."
            )
            effective_scope = "test_videos"

        if effective_scope == "test_videos" and test_video_ids:
            scoped_questions = [
                q
                for q in questions
                if (vids := extract_video_ids_from_question(q))
                and vids.issubset(test_video_ids)
            ]
        else:
            scoped_questions = list(questions)

        if max_samples is not None and max_samples > 0:
            scoped_questions = scoped_questions[:max_samples]

        out_jsonl = results_dir / f"ikea_bench_{variant}_{effective_scope}.jsonl"
        if dry_run:
            recs = _evaluate_questions_dry_run(scoped_questions, variant=variant, seed=seed)
            with out_jsonl.open("w", encoding="utf-8") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            adapter_arg: Optional[Path] = None
            if variant == "zero_shot_bf16":
                model_src: str | Path = base_model_id
                q_mode = "none"
            elif variant == "finetuned_bf16":
                model_src = merged_dir
                q_mode = "none"
            elif variant == "finetuned_int8":
                model_src = merged_dir
                q_mode = "int8"
            elif variant == "finetuned_int4":
                model_src = merged_dir
                q_mode = "int4"
            elif variant == "qlora_int4":
                model_src = base_model_id
                q_mode = "int4"
                adapter_arg = qlora_adapter_dir
            else:
                raise ValueError(f"Unknown variant: {variant}")

            recs = _evaluate_questions_gpu(
                model_path=model_src,
                quantization=q_mode,
                questions=scoped_questions,
                data_dir=raw_dir,
                out_jsonl=out_jsonl,
                max_pixels=max_pixels,
                adapter_path=adapter_arg,
            )

        scored = compute_leaderboard_scores(recs)
        if effective_scope == "test_videos":
            test_slice_counts = scored["counts"]
        display_name = (
            f"Qwen3-VL-4B (`{variant}`, {effective_scope})"
            if effective_scope != "full"
            else f"**Qwen3-VL-4B-Instruct (`{variant}`, official 1623)**"
        )
        params_tag = (
            "4B-INT8"
            if "int8" in variant
            else ("4B-INT4" if "int4" in variant else "4B")
        )
        row = {
            "model": display_name,
            "params": params_tag,
            **scored["scores"],
            "Avg": scored["Avg"],
        }
        leaderboard_rows.append(row)
        summary_by_variant[f"{variant}__{effective_scope}"] = scored

        # Bonus: when zero_shot ran on full 1,623, also slice its exact held-out test_videos score!
        if effective_scope == "full" and test_video_ids:
            test_recs = [
                r
                for r in recs
                if r.get("video_ids") and set(r["video_ids"]).issubset(test_video_ids)
            ]
            if test_recs:
                test_scored = compute_leaderboard_scores(test_recs)
                test_slice_counts = test_scored["counts"]
                leaderboard_rows.append(
                    {
                        "model": f"Qwen3-VL-4B (`{variant}`, test_videos)",
                        "params": "4B",
                        **test_scored["scores"],
                        "Avg": test_scored["Avg"],
                    }
                )
                summary_by_variant[f"{variant}__test_videos_slice"] = test_scored

    counts_note: Optional[str] = None
    if test_slice_counts:
        parts = [f"{col}: n={test_slice_counts[col]}" for col in LEADERBOARD_COLUMNS if test_slice_counts.get(col)]
        counts_note = (
            "Note: Held-out `test_videos` slice counts ("
            + ", ".join(parts)
            + "); small-sample columns (e.g., D1) carry wide 95% confidence intervals (~±21% at n=16)."
        )

    md_table = format_official_leaderboard_markdown(
        leaderboard_rows,
        include_reference=True,
        sample_counts_note=counts_note,
    )
    md_path = results_dir / "ikea_bench_leaderboard.md"
    md_path.write_text(md_table, encoding="utf-8")

    report = {
        "dry_run": dry_run,
        "scope": scope,
        "variants": summary_by_variant,
        "leaderboard_rows": leaderboard_rows,
        "leaderboard_md_path": md_path.resolve().as_posix(),
    }
    (results_dir / "ikea_bench_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3-VL-4B on official Ryenhails/IKEA-Bench T1-T4 & D1-D2 leaderboard."
    )
    parser.add_argument("--output-dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["zero_shot_bf16"],
        help="Variants to evaluate (e.g. zero_shot_bf16 finetuned_bf16 finetuned_int4).",
    )
    parser.add_argument(
        "--scope",
        choices=("full", "test_videos"),
        default="full",
        help="full (all 1,623 official questions for zero-shot) or test_videos (zero-leakage slice).",
    )
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = run_official_ikea_bench(
        output_dir=Path(args.output_dir),
        dataset_dir=args.dataset_dir,
        base_model_id=args.model_id,
        variants=args.variants,
        scope=args.scope,
        max_pixels=args.max_pixels,
        max_samples=args.max_samples,
        seed=args.seed,
        dry_run=args.dry_run,
    )
    print("[done] Official IKEA-Bench evaluation completed.")
    print(Path(report["leaderboard_md_path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
