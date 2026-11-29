# AGENTS.md — Autonomous Coding Rules & Workflow

## Project Mission
Build an end-to-end **Factory Video Understanding & Quantized VLM Pipeline** in Python using **Qwen3-VL-4B-Instruct**, lightweight **person/hand workstation ROI tracking**, **LoRA/QLoRA fine-tuning** on multi-frame assembly videos, **INT4/INT8 post-training quantization**, and **confidence-based reliability gating**. The codebase is authored and smoke-tested locally on CPU and executed end-to-end on **Google Colab Pro (L4/A100 GPU)**.

## Architectural Principles
1. **Modular `src/` Package + Thin Colab Notebook:**
   - Place all core logic inside `src/` as clean, modular Python scripts with `argparse` CLIs.
   - Keep `notebooks/run_on_colab.ipynb` thin: each cell calls a `src/` CLI script, renders inline charts/annotated videos, and persists artifacts to `--output-dir` (defaulting to `/content/drive/MyDrive/factory_video_vlm` when Google Drive is mounted, or `./outputs` locally).
2. **Local CPU Smoke-Testability:**
   - The local development machine may not have an NVIDIA GPU. Support `--dry-run` and `--max-samples 8` across data preparation, tracking, evaluation, and quantization scripts so every module can be verified locally on CPU before running full GPU training on Colab.
3. **Qwen3-VL Model & Precision Guardrails:**
   - Use **`Qwen/Qwen3-VL-4B-Instruct`** (or `unsloth/Qwen3-VL-4B-Instruct`) as the primary backbone so it fits comfortably on both Colab Pro GPUs and edge targets (e.g., NVIDIA Jetson Orin / 8 GB VRAM cards).
   - Always train in **`bf16`** (never `fp16`, which causes instability in Qwen3-VL) and keep the Vision Transformer (ViT) tower frozen by default while applying LoRA to the LLM attention and MLP projection layers.
   - Cap visual resolution per frame (`max_pixels = 256 * 32 * 32`) so 8-frame video clips fit cleanly within VRAM budgets.
4. **Crash-Resilient Checkpointing:**
   - Save LoRA checkpoints every `200` steps directly to `--output-dir` and support `--resume-from-checkpoint`.
5. **Reproducible Environment & Path Handling:**
   - Resolve all paths with `pathlib.Path` relative to the project root or CLI arguments. Pin compatible versions (`transformers>=4.57.0`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`, `ultralytics`, `huggingface_hub`).

## Verification Standards
- Maintain `tests/test_pipeline.py` covering:
  1. Video clip sampling and workstation hand/object ROI cropping on dummy frames.
  2. Dataset formatting into Qwen3-VL multi-frame conversational schema (verifying exact alignment between image/video placeholders and frame tensors).
  3. Structured JSON output parser and log-probability confidence gate logic.
- Run `pytest` locally and fix any errors before completing each milestone.
