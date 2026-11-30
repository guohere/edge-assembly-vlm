"""Milestone 3: LoRA fine-tuning of Qwen/Qwen3-VL-4B-Instruct on multi-frame clips.

Enforces AGENTS.md & PROJECT_SPEC.md guardrails:
  - Base model: `Qwen/Qwen3-VL-4B-Instruct`
  - Precision : `bf16=True` (never `fp16`), gradient checkpointing enabled
  - Vision    : Vision Transformer (`visual.*`) frozen by default; `max_pixels = 256 * 32 * 32`
  - LoRA      : `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on LLM attention & MLP projections
  - Checkpoints saved every `200` steps to `--output-dir/checkpoints` with `--resume-from-checkpoint`
  - Exports merged full-precision `bf16` weights to `--output-dir/merged_bf16`

Supports `--dry-run` and `--max-samples 8` for local CPU smoke testing without
downloading model weights or requiring a GPU.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data.schema import (
    DEFAULT_MAX_PIXELS,
    resolve_default_output_dir,
    validate_qwen3_vl_conversation,
)
from src.train.vlm_utils import (
    DEFAULT_MODEL_ID,
    load_jsonl,
    load_pil_frames_from_messages,
    load_qwen3_vl_model_and_processor,
    replace_image_paths_with_pil,
    resolve_dataset_dir,
)

LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class Qwen3VLLoRAConfig:
    """Validated training & LoRA configuration for Qwen3-VL-4B-Instruct."""

    model_id: str = DEFAULT_MODEL_ID
    max_pixels: int = DEFAULT_MAX_PIXELS
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = LORA_TARGET_MODULES
    freeze_vision_tower: bool = True
    unfreeze_projector: bool = True
    qlora: bool = False
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    save_steps: int = 200
    logging_steps: int = 10
    seed: int = 42

    def validate(self) -> None:
        if not self.bf16 or self.fp16:
            raise ValueError(
                "Qwen3-VL MUST train in bf16 (bf16=True, fp16=False) to avoid numerical instability."
            )
        if self.max_pixels <= 0 or self.max_pixels > DEFAULT_MAX_PIXELS:
            raise ValueError(
                f"max_pixels ({self.max_pixels}) must be in (0, {DEFAULT_MAX_PIXELS}]."
            )
        if self.save_steps <= 0:
            raise ValueError(f"save_steps must be positive, got {self.save_steps}.")


def freeze_vision_encoder(
    model: Any,
    unfreeze_projector: bool = True,
) -> Tuple[int, int, int]:
    """Freeze Vision Transformer (`visual.*`) blocks, optionally keeping `merger` projector trainable.

    Keeping the ViT blocks frozen honors memory & stability guardrails while
    unfreezing the lightweight multimodal projector (`merger` / `deepstack_merger_list`)
    closes the visual-to-language alignment gap documented in IKEA-Bench.
    """
    frozen = 0
    projector_unfrozen = 0
    total = 0
    for name, param in model.named_parameters():
        total += param.numel()
        parts = name.split(".")
        if "visual" in parts:
            is_projector = any("merger" in p for p in parts)
            if unfreeze_projector and is_projector and param.is_floating_point():
                param.requires_grad = True
                projector_unfrozen += param.numel()
            else:
                param.requires_grad = False
                frozen += param.numel()
    return frozen, projector_unfrozen, total


def find_latest_checkpoint(checkpoints_dir: Path) -> Optional[Path]:
    """Return highest-step `checkpoint-*` subdirectory if present."""
    if not checkpoints_dir.exists():
        return None
    candidates = []
    for p in checkpoints_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-")[-1])
                candidates.append((step, p))
            except ValueError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


class AssemblyClipDataset:
    """Lightweight dataset wrapper over prepared/tracked JSONL clip records."""

    def __init__(self, records: Sequence[Dict[str, Any]], max_pixels: int = DEFAULT_MAX_PIXELS) -> None:
        self.records = list(records)
        self.max_pixels = max_pixels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


class Qwen3VLMultiFrameCollator:
    """Collate multi-frame Qwen3-VL conversations with assistant-only label masking."""

    def __init__(self, processor: Any, max_pixels: int = DEFAULT_MAX_PIXELS) -> None:
        self.processor = processor
        self.max_pixels = max_pixels

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        full_texts: List[str] = []
        prompt_texts: List[str] = []
        all_images: List[Any] = []
        per_sample_images: List[List[Any]] = []

        for sample in batch:
            messages = sample["messages"]
            pil_frames = load_pil_frames_from_messages(messages, max_pixels=self.max_pixels)
            full_with_pil = replace_image_paths_with_pil(messages, pil_frames)
            prompt_with_pil = replace_image_paths_with_pil(
                [m for m in messages if m.get("role") != "assistant"],
                pil_frames,
            )

            full_texts.append(
                self.processor.apply_chat_template(
                    full_with_pil,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            prompt_texts.append(
                self.processor.apply_chat_template(
                    prompt_with_pil,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            all_images.extend(pil_frames)
            per_sample_images.append(pil_frames)

        model_inputs = self.processor(
            text=full_texts,
            images=all_images,
            padding=True,
            return_tensors="pt",
        )

        labels = model_inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask system + user prompt tokens (including vision pad tokens) so loss is assistant-only
        for idx, (prompt_str, sample_imgs) in enumerate(zip(prompt_texts, per_sample_images)):
            prompt_enc = self.processor(
                text=[prompt_str],
                images=sample_imgs,
                padding=False,
                return_tensors="pt",
            )
            prompt_len = int(prompt_enc["input_ids"].shape[1])
            labels[idx, :prompt_len] = -100

        model_inputs["labels"] = labels
        return model_inputs


def run_finetuning(
    output_dir: Path,
    cfg: Qwen3VLLoRAConfig,
    data_dir: Optional[Path] = None,
    resume_from_checkpoint: Optional[str] = None,
    max_samples: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute Qwen3-VL-4B-Instruct LoRA fine-tuning (or CPU dry-run verification)."""
    cfg.validate()
    resolved_data_dir = resolve_dataset_dir(output_dir, explicit_data_dir=data_dir)
    train_records = load_jsonl(resolved_data_dir / "train.jsonl", max_samples=max_samples)
    val_records = load_jsonl(resolved_data_dir / "val.jsonl", max_samples=max_samples)
    if not train_records:
        raise RuntimeError(f"No training records found under {resolved_data_dir / 'train.jsonl'}.")

    # Always verify schema & image loading on every sample before spending GPU cycles
    total_frames_checked = 0
    for rec in train_records + val_records:
        validate_qwen3_vl_conversation(
            messages=rec["messages"],
            expected_frame_paths=rec["frame_paths"],
            expected_num_frames=len(rec["frame_paths"]),
            max_pixels_limit=cfg.max_pixels,
            require_assistant=True,
        )
        if dry_run:
            pil_frames = load_pil_frames_from_messages(rec["messages"], max_pixels=cfg.max_pixels)
            for img in pil_frames:
                assert img.size[0] * img.size[1] <= cfg.max_pixels
            total_frames_checked += len(pil_frames)

    checkpoints_dir = output_dir / ("checkpoints_qlora" if cfg.qlora else "checkpoints")
    lora_dir = output_dir / ("qlora_adapter" if cfg.qlora else "lora_adapter")
    merged_dir = output_dir / "merged_bf16"
    summary_file = output_dir / ("training_summary_qlora.json" if cfg.qlora else "training_summary.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        summary = {
            "dry_run": True,
            "qlora": cfg.qlora,
            "data_dir": resolved_data_dir.resolve().as_posix(),
            "num_train_clips": len(train_records),
            "num_val_clips": len(val_records),
            "total_frames_validated": total_frames_checked,
            "config": asdict(cfg),
            "checkpoints_dir": checkpoints_dir.resolve().as_posix(),
            "lora_adapter_dir": lora_dir.resolve().as_posix(),
            "merged_bf16_dir": None if cfg.qlora else merged_dir.resolve().as_posix(),
        }
        summary_file.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        return summary

    # Full GPU fine-tuning path (Colab Pro L4 / A100)
    already_done = (
        (lora_dir / "adapter_config.json").exists()
        if cfg.qlora
        else (merged_dir / "config.json").exists()
    )
    if already_done and resume_from_checkpoint == "auto":
        target_artifact = lora_dir if cfg.qlora else merged_dir
        print(f"[train] Trained artifact already exists at {target_artifact}; skipping re-training.")
        if summary_file.exists():
            return json.loads(summary_file.read_text(encoding="utf-8"))
        return {
            "dry_run": False,
            "qlora": cfg.qlora,
            "resumed_completed": True,
            "data_dir": resolved_data_dir.resolve().as_posix(),
            "num_train_clips": len(train_records),
            "num_val_clips": len(val_records),
            "lora_adapter_dir": lora_dir.resolve().as_posix(),
            "merged_bf16_dir": None if cfg.qlora else merged_dir.resolve().as_posix(),
            "config": asdict(cfg),
        }

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for full Qwen3-VL-4B fine-tuning. "
            "Pass --dry-run for local CPU smoke testing."
        )

    model, processor = load_qwen3_vl_model_and_processor(
        model_name_or_path=cfg.model_id,
        quantization="int4" if cfg.qlora else "none",
        max_pixels=cfg.max_pixels,
        attn_implementation="sdpa",
        padding_side="right",
    )

    if cfg.qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
        )

    frozen_vit_params = 0
    projector_params = 0
    if cfg.freeze_vision_tower:
        frozen_vit_params, projector_params, _ = freeze_vision_encoder(
            model,
            unfreeze_projector=cfg.unfreeze_projector,
        )

    model.config.use_cache = False
    if cfg.gradient_checkpointing and not cfg.qlora:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # Keep ViT encoder blocks strictly frozen; optionally adapt visual.merger projector via LoRA
    target_modules: List[str] = list(cfg.target_modules)
    if cfg.unfreeze_projector:
        for mod_name, mod in model.named_modules():
            if (
                "visual" in mod_name
                and "merger" in mod_name
                and type(mod).__name__ in ("Linear", "Linear4bit", "Linear8bitLt")
            ):
                target_modules.append(mod_name)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    mode_tag = "QLoRA-INT4" if cfg.qlora else "LoRA-BF16"
    print(
        f"[train:{mode_tag}] Frozen ViT params: {frozen_vit_params:,} | "
        f"Projector adapted: {cfg.unfreeze_projector} ({projector_params:,} base params) | "
        f"Trainable LoRA params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.2f}%)"
    )

    train_ds = AssemblyClipDataset(train_records, max_pixels=cfg.max_pixels)
    val_ds = AssemblyClipDataset(val_records, max_pixels=cfg.max_pixels) if val_records else None
    collator = Qwen3VLMultiFrameCollator(processor=processor, max_pixels=cfg.max_pixels)

    import inspect
    import math

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eff_batch = max(1, cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps)
    total_opt_steps = max(1, math.ceil(len(train_records) / eff_batch) * int(math.ceil(cfg.num_train_epochs)))
    warmup_kwargs: Dict[str, Any] = (
        {"warmup_ratio": cfg.warmup_ratio}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": max(1, int(round(total_opt_steps * cfg.warmup_ratio)))}
    )

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim="paged_adamw_8bit" if cfg.qlora else "adamw_torch",
        bf16=True,
        fp16=False,
        gradient_checkpointing=cfg.gradient_checkpointing,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=3,
        eval_strategy="epoch" if val_ds is not None else "no",
        logging_steps=cfg.logging_steps,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        seed=cfg.seed,
        report_to="none",
        **warmup_kwargs,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    resume_arg: Optional[str] = None
    if resume_from_checkpoint:
        if resume_from_checkpoint.lower() == "auto":
            latest = find_latest_checkpoint(checkpoints_dir)
            resume_arg = str(latest) if latest is not None else None
        else:
            resume_arg = resume_from_checkpoint

    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    train_metrics = dict(train_result.metrics)

    # Save adapter (always kept unmerged in BF16 for QLoRA inference!)
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))

    merged_out_str: Optional[str] = None
    if not cfg.qlora:
        # Merge BF16 LoRA weights into full-precision BF16 checkpoint for evaluation & PTQ
        print(f"[train] Merging LoRA adapter into BF16 model at {merged_dir}...")
        merged_model = model.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        merged_out_str = merged_dir.resolve().as_posix()
    else:
        print(
            f"[train:QLoRA-INT4] Saved quantization-aware BF16 LoRA adapter to {lora_dir} "
            "(kept unmerged on top of 4-bit NF4 base to avoid Merge-then-PTQ erasure)."
        )

    summary = {
        "dry_run": False,
        "qlora": cfg.qlora,
        "data_dir": resolved_data_dir.resolve().as_posix(),
        "num_train_clips": len(train_records),
        "num_val_clips": len(val_records),
        "frozen_vit_params": frozen_vit_params,
        "trainable_lora_params": trainable_params,
        "total_params": total_params,
        "train_metrics": train_metrics,
        "lora_adapter_dir": lora_dir.resolve().as_posix(),
        "merged_bf16_dir": merged_out_str,
        "config": asdict(cfg),
    }
    summary_file.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune Qwen/Qwen3-VL-4B-Instruct on multi-frame assembly clips."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_default_output_dir(),
        help="Root output directory for checkpoints, lora_adapter, and merged_bf16.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional explicit dataset directory (defaults to tracked_data/ or prepared_data/).",
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--freeze-projector",
        action="store_true",
        help="Also freeze visual.merger projector (default adapts merger via LoRA while keeping ViT blocks frozen).",
    )
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="Train quantization-aware QLoRA directly on 4-bit NF4 base weights (saves unmerged qlora_adapter/).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint path or 'auto' to resume from latest checkpoint in output-dir/checkpoints.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap train/val samples (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset schema, pixel caps, and LoRA config on CPU without GPU training.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = Qwen3VLLoRAConfig(
        model_id=args.model_id,
        max_pixels=args.max_pixels,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        unfreeze_projector=not args.freeze_projector,
        qlora=args.qlora,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        save_steps=args.save_steps,
        seed=args.seed,
    )
    summary = run_finetuning(
        output_dir=Path(args.output_dir),
        cfg=cfg,
        data_dir=args.data_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_samples=args.max_samples,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if summary["dry_run"] else "GPU TRAIN"
    print(f"[done] Qwen3-VL fine-tuning ({mode}) completed.")
    print(f"  Train clips : {summary['num_train_clips']}")
    print(f"  Val clips   : {summary['num_val_clips']}")
    print(f"  Merged BF16 : {summary['merged_bf16_dir']}")


if __name__ == "__main__":
    main()
