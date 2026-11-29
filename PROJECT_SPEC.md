# PROJECT_SPEC.md — Shop-Floor Assembly Step Recognition & Edge VLM Optimization

## 1. Overview & Portfolio Objective
Manufacturing lines require real-time visibility into manual assembly stations without streaming raw worker video to the cloud. This project implements a complete **Station Tracking → Temporal Video VLM → Quantized Edge Inference → Production Reliability Gate** pipeline:

1. **Workstation & Hand/Part ROI Tracking:** Detects workers, hands, and active assembly components in factory video frames, generating stabilized workstation crops and multi-frame temporal windows ($T = 8$ frames with explicit timestamps).
2. **Fine-Tuning `Qwen3-VL-4B-Instruct` on Look-Alike Assembly Steps:** Adapts a modern open-weight VLM via LoRA on real human assembly videos (`Ryenhails/ikea-bench`, self-contained on Hugging Face Hub) to distinguish visually similar procedural steps (e.g., *aligning panel*, *inserting dowel*, *fastening screw*, *attaching leg*) and emit structured JSON cycle events.
3. **Edge Quantization & Accuracy–Latency Pareto Benchmark:** Evaluates **Zero-Shot BF16** vs. **Fine-Tuned BF16** vs. **Quantized INT4 (NF4 / GPTQ-style W4A16)** on accuracy, macro-F1 on look-alike step pairs, peak VRAM (GB), and clip latency (ms).
4. **Early Failure Detection (Selective Prediction Gate):** Extracts token-level log-probabilities and temporal sliding-window consistency scores to automatically flag ambiguous or occluded clips before they corrupt factory cycle-time analytics.

---

## 2. Repository Structure
```text
almetra-factory-video-vlm/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── prepare_assembly_data.py  # Downloads Ryenhails/ikea-bench & builds 8-frame temporal step clips
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── station_tracker.py        # YOLOv8/YOLO11 + ByteTrack worker/hand/part ROI tracker & cropper
│   ├── train/
│   │   ├── __init__.py
│   │   └── finetune_qwen3_vl.py      # LoRA fine-tuning of Qwen/Qwen3-VL-4B-Instruct on multi-frame clips
│   ├── quant/
│   │   ├── __init__.py
│   │   └── quantize_and_bench.py     # Merges LoRA, exports INT4/INT8 variants, benchmarks VRAM & latency
│   └── eval/
│       ├── __init__.py
│       ├── evaluate_video_vlm.py     # Evaluates Zero-Shot vs. FT-BF16 vs. FT-INT4 + look-alike confusion matrix
│       ├── reliability_gate.py       # Logprob confidence + temporal smoothing filter & Risk-Coverage curve
│       └── render_annotated_video.py # Renders demo MP4/GIF with tracking boxes, step timeline & confidence bar
├── notebooks/
│   └── run_on_colab.ipynb            # 6-cell plug-and-play notebook for Google Colab Pro (L4/A100)
└── tests/
    └── test_pipeline.py              # Local CPU unit & schema tests
```

---

## 3. Detailed Component Specifications

### Milestone 1: Dataset Preparation & Temporal Clip Builder (`src/data/prepare_assembly_data.py`)

* **Dataset Source:** Download `Ryenhails/ikea-bench` (~300 MB) programmatically via `huggingface_hub.snapshot_download` so Colab requires zero manual file uploads.
* **Clip Construction:**
  * Group sequential video frames by assembly video ID and ground-truth procedural step label.
  * Sample uniform $T = 8$ frame clips per step segment with relative timestamps (`t=0.0s` to `t=3.5s`) to leverage Qwen3-VL's **Text–Timestamp Alignment**.
  * Create a deterministic train/val/test split grouped by **assembly video ID** (preventing frame leakage across splits).
  * Identify the top 4 most visually similar ("look-alike") step pairs in the dataset and tag them in `metadata.json` for targeted error analysis.
* **Target Schema (Structured JSON):**
```json
{
  "step_label": "insert_wooden_dowel",
  "phase": "subassembly",
  "hands_active": true,
  "summary": "Worker aligns and presses wooden dowel into pre-drilled side panel hole."
}
```

### Milestone 2: Station & Hand/Part ROI Tracker (`src/tracking/station_tracker.py`)

* **Tracking Pipeline:**
  * Use `ultralytics` (`yolov8n.pt` / `yolo11n.pt`) with built-in **ByteTrack** (`model.track(..., persist=True)`) to track worker bounding boxes and active workstation objects across consecutive frames, plus skin/hand region proposals or workstation ROI union boxes.
  * Compute a temporally smoothed **Active Workstation Crop** around the worker's hands and assembly sub-parts, stripping irrelevant background clutter before passing frames to the VLM.
  * Include a `--skip-tracking` fallback flag so raw full-frame clips and ROI-cropped clips can be compared cleanly in evaluation.

### Milestone 3: Fine-Tuning `Qwen3-VL-4B-Instruct` (`src/train/finetune_qwen3_vl.py`)

* **Model & LoRA Setup:**
  * Base model: `Qwen/Qwen3-VL-4B-Instruct`.
  * Freeze vision encoder (`visual.*`), apply LoRA (`r=16, lora_alpha=32, lora_dropout=0.05`) to language attention and MLP modules (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
  * Training precision: `bf16=True`, gradient checkpointing enabled, `max_pixels = 256 * 32 * 32` per frame.
  * Train for `3` epochs (`batch_size=2`, `gradient_accumulation_steps=8`, effective batch `16`, learning rate `2e-4` with cosine schedule).
  * Save merged full-precision (`bf16`) weights to `--output-dir/merged_bf16` upon completion.

### Milestone 4: Edge Quantization & Latency Benchmark (`src/quant/quantize_and_bench.py`)

* **Model Variants Evaluated:**
  1. `zero_shot_bf16`: Unmodified `Qwen/Qwen3-VL-4B-Instruct`.
  2. `finetuned_bf16`: Merged LoRA model in `bf16`.
  3. `finetuned_int4`: 4-bit quantized (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`) + optional `torch.compile` / SDPA flash attention for edge inference simulation.
* **Hardware & Speed Metrics:**
  * Measure peak GPU memory allocated (`torch.cuda.max_memory_allocated()` in GB), warm-up-excluded mean & p95 latency per 8-frame clip (ms), and effective real-time throughput (clips/sec).

### Milestone 5: Evaluation, Reliability Gate & Visual Demo (`src/eval/`)

* **Accuracy & Look-Alike Step Analysis (`evaluate_video_vlm.py`):**
  * Report Overall Step Accuracy, Macro-F1, JSON Schema Validity Rate (%), and **Look-Alike Pair Accuracy** across `zero_shot_bf16`, `finetuned_bf16`, and `finetuned_int4`.
  * Export a clean Markdown comparison table (`results/benchmark_table.md`) and confusion matrix plot (`results/confusion_matrix.png`).
* **Production Reliability Gate (`reliability_gate.py`):**
  * Extract mean log-probability over the generated `step_label` tokens as an uncertainty score $u(x)$ and apply temporal majority smoothing across sliding clips.
  * Generate a **Risk–Coverage Curve** (`results/risk_coverage.png`) showing how abstaining on the lowest-confidence 15% of ambiguous/occluded clips boosts automated production accuracy above >92% while routing uncertain clips to human review.
* **Demo Video Generator (`render_annotated_video.py`):**
  * Outputs a side-by-side MP4 + GIF (`results/factory_demo.gif`) displaying:
    * Left: Live factory video with **ByteTrack worker/workstation ROI bounding boxes**.
    * Right: **Predicted Assembly Step**, **Confidence Meter (Pass vs. Flagged for Review)**, **Model Precision (`INT4 Edge`)**, and **Inference Latency (ms)**.

### Milestone 6: Colab Pro Notebook & GitHub Documentation

* **`notebooks/run_on_colab.ipynb`:**
  * Cell 1: Check GPU (`nvidia-smi`), mount Google Drive, clone repo, install dependencies.
  * Cell 2: Run `pytest` CPU smoke tests + download & inspect sample clips from `Ryenhails/ikea-bench`.
  * Cell 3: Run `station_tracker.py` to generate ROI-cropped temporal clips.
  * Cell 4: Fine-tune `Qwen3-VL-4B-Instruct` (`finetune_qwen3_vl.py`).
  * Cell 5: Run `quantize_and_bench.py` + `evaluate_video_vlm.py` + `reliability_gate.py`.
  * Cell 6: Render `results/factory_demo.gif` and print the final Markdown benchmark table for `README.md`.
