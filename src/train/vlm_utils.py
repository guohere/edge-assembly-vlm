"""Shared Qwen3-VL model loading, multimodal input preparation, and logprob helpers."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.data.schema import DEFAULT_MAX_PIXELS, extract_image_entries

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"


def load_jsonl(path: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load JSONL records with optional sample limit."""
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def resolve_dataset_dir(output_dir: Path, explicit_data_dir: Optional[Path] = None) -> Path:
    """Prefer `tracked_data/` when available, else fall back to `prepared_data/`."""
    if explicit_data_dir is not None:
        return explicit_data_dir
    tracked = output_dir / "tracked_data"
    if (tracked / "train.jsonl").exists() or (tracked / "test.jsonl").exists():
        return tracked
    prepared = output_dir / "prepared_data"
    if (prepared / "train.jsonl").exists() or (prepared / "test.jsonl").exists():
        return prepared
    raise FileNotFoundError(
        f"Neither {tracked} nor {prepared} contains dataset JSONL splits."
    )


def load_pil_frames_from_messages(
    messages: Sequence[Dict[str, Any]],
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> List[Image.Image]:
    """Load RGB PIL frames from Qwen3-VL messages and enforce per-frame pixel cap."""
    image_entries = extract_image_entries(messages)
    pil_images: List[Image.Image] = []
    for entry in image_entries:
        src = entry["image"]
        if isinstance(src, Image.Image):
            img = src.convert("RGB")
        else:
            with Image.open(Path(str(src))) as opened:
                img = opened.convert("RGB")

        w, h = img.size
        cap = min(max_pixels, int(entry.get("max_pixels", max_pixels)))
        if w * h > cap:
            scale = math.sqrt(cap / float(w * h))
            new_w = max(32, int(round((w * scale) / 32.0)) * 32)
            new_h = max(32, int(round((h * scale) / 32.0)) * 32)
            # Ensure rounded dimensions never exceed pixel cap
            while new_w * new_h > cap and (new_w > 32 or new_h > 32):
                if new_w >= new_h and new_w > 32:
                    new_w -= 32
                elif new_h > 32:
                    new_h -= 32
                else:
                    break
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        pil_images.append(img)
    return pil_images


def replace_image_paths_with_pil(
    messages: Sequence[Dict[str, Any]],
    pil_images: Sequence[Image.Image],
) -> List[Dict[str, Any]]:
    """Return a copy of `messages` with image paths replaced by loaded PIL objects."""
    img_iter = iter(pil_images)
    out: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            out.append(dict(msg))
            continue
        new_content = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image":
                new_block = dict(block)
                new_block["image"] = next(img_iter)
                new_content.append(new_block)
            else:
                new_content.append(dict(block) if isinstance(block, dict) else block)
        out.append({"role": msg["role"], "content": new_content})
    return out


def inspect_quantized_layers(model: Any) -> Dict[str, Any]:
    """Count BF16 Linear vs 4-bit (Linear4bit) vs 8-bit (Linear8bitLt) layers in ViT vs LLM."""
    counts: Dict[str, Dict[str, int]] = {
        "visual": {"bf16_linear": 0, "int4_linear": 0, "int8_linear": 0},
        "language_model": {"bf16_linear": 0, "int4_linear": 0, "int8_linear": 0},
    }
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name not in ("Linear", "Linear4bit", "Linear8bitLt"):
            continue
        bucket = "visual" if "visual" in name.split(".") else "language_model"
        if cls_name == "Linear4bit":
            counts[bucket]["int4_linear"] += 1
        elif cls_name == "Linear8bitLt":
            counts[bucket]["int8_linear"] += 1
        else:
            counts[bucket]["bf16_linear"] += 1
    return counts


def load_qwen3_vl_model_and_processor(
    model_name_or_path: str | Path = DEFAULT_MODEL_ID,
    quantization: str = "none",
    max_pixels: int = DEFAULT_MAX_PIXELS,
    attn_implementation: str = "sdpa",
    use_compile: bool = False,
    padding_side: str = "left",
    adapter_path: Optional[str | Path] = None,
) -> Tuple[Any, Any]:
    """Load Qwen3-VL in BF16 (default), NF4 INT4, INT8, or QLoRA (NF4 base + BF16 adapter)."""
    import logging
    import warnings
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    # Silence repetitive bitsandbytes INT8 bf16->fp16 cast warnings
    warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

    try:
        from transformers import Qwen3VLForConditionalGeneration as VLMClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as VLMClass

    model_str = str(model_name_or_path)
    processor_src = str(adapter_path) if adapter_path is not None and (Path(adapter_path) / "preprocessor_config.json").exists() else model_str
    processor = AutoProcessor.from_pretrained(
        processor_src,
        max_pixels=max_pixels,
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = padding_side

    kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": attn_implementation,
    }

    # Mixed-precision edge quantization: keep lightweight ViT (`model.visual`) +
    # multimodal projector (`merger`) + `lm_head` in BF16 while quantizing the 4B LLM.
    # NOTE: transformers v5 checks full dotted prefixes (`model.visual`), not just `"visual"`.
    vlm_skip_modules = [
        "model.visual",
        "visual",
        "model.visual.merger",
        "merger",
        "lm_head",
    ]

    if quantization == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=vlm_skip_modules,
        )
    elif quantization == "int8":
        # bitsandbytes LLM.int8() runs natively in float16; passing torch_dtype=float16
        # prevents 100k+ MatMul8bitLt bf16->fp16 cast warnings & speeds up INT8 inference.
        kwargs["torch_dtype"] = torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=vlm_skip_modules,
        )
    elif quantization == "none":
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported quantization mode: {quantization}")

    model = VLMClass.from_pretrained(model_str, **kwargs)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    if quantization in ("int4", "int8"):
        layer_stats = inspect_quantized_layers(model)
        print(f"[quant-check] {quantization} layer breakdown: {layer_stats}")

    if use_compile and hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")
    return model, processor


def extract_step_label_token_logprob(
    token_texts: Sequence[str],
    token_logprobs: Sequence[float],
) -> Tuple[float, float]:
    """Compute mean log-prob and exp confidence over generated `step_label` value tokens.

    Scans concatenated token offsets for `"step_label": "<value>"` and averages
    the log-probabilities of tokens overlapping `<value>`. Falls back to mean
    sequence log-prob if JSON formatting is malformed.
    """
    if not token_texts or not token_logprobs or len(token_texts) != len(token_logprobs):
        return -5.0, math.exp(-5.0)

    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for tok in token_texts:
        start = cursor
        cursor += len(tok)
        offsets.append((start, cursor))
    full_text = "".join(token_texts)

    import re

    match = re.search(r'"step_label"\s*:\s*"([^"]+)"', full_text)
    if match:
        val_start, val_end = match.span(1)
        selected = [
            float(lp)
            for (s, e), lp in zip(offsets, token_logprobs)
            if e > val_start and s < val_end
        ]
        if selected:
            mean_lp = sum(selected) / float(len(selected))
            return round(mean_lp, 6), round(float(math.exp(mean_lp)), 6)

    mean_all = sum(float(lp) for lp in token_logprobs) / float(len(token_logprobs))
    return round(mean_all, 6), round(float(math.exp(mean_all)), 6)


def generate_clip_prediction(
    model: Any,
    processor: Any,
    messages: Sequence[Dict[str, Any]],
    max_pixels: int = DEFAULT_MAX_PIXELS,
    max_new_tokens: int = 160,
) -> Dict[str, Any]:
    """Run single-clip inference and return raw JSON text, latency (ms), and logprobs."""
    import torch

    prompt_messages = [m for m in messages if m.get("role") != "assistant"]
    pil_frames = load_pil_frames_from_messages(prompt_messages, max_pixels=max_pixels)
    prompt_with_pil = replace_image_paths_with_pil(prompt_messages, pil_frames)

    text_prompt = processor.apply_chat_template(
        prompt_with_pil,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text_prompt],
        images=pil_frames,
        padding=True,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    input_len = inputs["input_ids"].shape[1]
    gen_ids = gen_out.sequences[0, input_len:]
    raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    token_texts: List[str] = []
    token_logprobs: List[float] = []
    if gen_out.scores:
        for step_idx, step_logits in enumerate(gen_out.scores):
            if step_idx >= len(gen_ids):
                break
            tok_id = int(gen_ids[step_idx].item())
            log_probs = torch.log_softmax(step_logits[0].float(), dim=-1)
            tok_lp = float(log_probs[tok_id].item())
            tok_str = processor.tokenizer.decode([tok_id], skip_special_tokens=False)
            token_texts.append(tok_str)
            token_logprobs.append(tok_lp)

    mean_step_lp, step_conf = extract_step_label_token_logprob(token_texts, token_logprobs)
    return {
        "raw_output": raw_text,
        "latency_ms": round(latency_ms, 2),
        "step_label_mean_logprob": mean_step_lp,
        "step_label_confidence": step_conf,
        "uncertainty": round(-mean_step_lp, 6),
        "num_generated_tokens": int(len(gen_ids)),
    }
