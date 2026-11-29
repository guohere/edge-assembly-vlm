# Shop-Floor Assembly Step Recognition & Edge VLM Optimization

An end-to-end **Factory Video Understanding & Quantized Edge VLM Pipeline** built around **`Qwen/Qwen3-VL-4B-Instruct`**, combining **workstation/hand ROI tracking**, **multi-frame LoRA fine-tuning**, **INT4 edge quantization**, and a **log-probability reliability gate**.

---

## Pipeline Architecture

```text
Factory Video Frames (Ryenhails/ikea-bench)
        │
        ▼
[1] Temporal Clip Builder (src/data/prepare_assembly_data.py)
    • Uniform T=8 frames + explicit Text–Timestamp Alignment (t=0.0s..3.5s)
    • Video-ID grouped train/val/test split (zero frame leakage)
    • Top-4 visually similar ("look-alike") step pair discovery
        │
        ▼
[2] Workstation & Hand/Part ROI Tracker (src/tracking/station_tracker.py)
    • YOLO11/YOLOv8 + ByteTrack persistent worker & part tracking
    • YCrCb hand + motion region fusion + zero-phase EMA crop smoothing
    • --skip-tracking flag for raw full-frame vs. ROI ablation
        │
        ▼
[3] Multi-Frame LoRA Fine-Tuning (src/train/finetune_qwen3_vl.py)
    • Qwen/Qwen3-VL-4B-Instruct in BF16 (frozen ViT, max_pixels=256*32*32)
    • LoRA (r=16, alpha=32) on LLM attention & MLP projections
    • Crash-resilient checkpoints every 200 steps + merged BF16 export
        │
        ▼
[4] Edge Quantization & Hardware Benchmark (src/quant/quantize_and_bench.py)
    • Zero-Shot BF16 vs. Fine-Tuned BF16 vs. Fine-Tuned INT4 (NF4 W4A16)
    • Peak GPU VRAM (GB), warm-up-excluded mean & p95 latency (ms), clips/s
        │
        ▼
[5] Evaluation, Reliability Gate & Annotated Demo (src/eval/)
    • Overall Acc, Macro-F1, JSON Validity, Look-Alike Pair Acc + Confusion Matrix
    • Step-label token log-prob uncertainty u(x) + temporal smoothing + Risk–Coverage Curve
    • Side-by-side factory_demo.mp4 & factory_demo.gif with ByteTrack boxes & confidence meter
```

---

## Repository Layout

```text
almetra-factory-video-vlm/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── schema.py                   # Qwen3-VL multi-frame schema & JSON parser
│   │   └── prepare_assembly_data.py    # Milestone 1: Dataset download & T=8 clip builder
│   ├── tracking/
│   │   └── station_tracker.py          # Milestone 2: YOLO + ByteTrack workstation ROI cropper
│   ├── train/
│   │   ├── vlm_utils.py                # Shared Qwen3-VL BF16/INT4 loader & log-prob extractor
│   │   └── finetune_qwen3_vl.py        # Milestone 3: BF16 LoRA trainer & BF16 weight merger
│   ├── quant/
│   │   └── quantize_and_bench.py       # Milestone 4: NF4 INT4 quantization & VRAM/latency bench
│   └── eval/
│       ├── evaluate_video_vlm.py       # Milestone 5A: Accuracy, F1, Look-Alike & Confusion Matrix
│       ├── reliability_gate.py         # Milestone 5B: Logprob gate, smoothing & Risk–Coverage
│       └── render_annotated_video.py   # Milestone 5C: Side-by-side MP4 + GIF demo renderer
├── notebooks/
│   └── run_on_colab.ipynb              # Milestone 6: 6-cell Google Colab Pro (L4/A100) notebook
└── tests/
    └── test_pipeline.py                # Local CPU unit & schema test suite
```

---

## Local CPU Smoke Test (No GPU Required)

Every stage supports `--dry-run` and `--max-samples 8` for fast end-to-end verification on CPU:

```bash
pip install -r requirements.txt

# 1) Unit & schema tests
pytest -v tests/test_pipeline.py

# 2) Full dry-run pipeline on CPU (creates outputs/results/{benchmark_table.md,*.png,factory_demo.gif})
python -m src.data.prepare_assembly_data --dry-run --max-samples 12 --output-dir ./outputs
python -m src.tracking.station_tracker --dry-run --output-dir ./outputs
python -m src.train.finetune_qwen3_vl --dry-run --output-dir ./outputs
python -m src.quant.quantize_and_bench --dry-run --max-samples 8 --output-dir ./outputs
python -m src.eval.evaluate_video_vlm --dry-run --max-samples 12 --output-dir ./outputs
python -m src.eval.reliability_gate --dry-run --output-dir ./outputs
python -m src.eval.render_annotated_video --dry-run --output-dir ./outputs
```

---

## Full GPU Execution on Google Colab Pro (L4 / A100)

1. Push this repository to GitHub (or upload the folder to `/content/drive/MyDrive/almetra-factory-video-vlm`).
2. Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in Google Colab and select **Runtime → Change runtime type → L4 or A100 GPU**.
3. Set `REPO_URL` in **Cell 1** (or rely on the Drive fallback path) and run **Cells 1–6** in order.
4. All checkpoints (`checkpoints/checkpoint-*`), merged weights (`merged_bf16/`), plots (`confusion_matrix.png`, `risk_coverage.png`), tables (`benchmark_table.md`), and demo media (`factory_demo.gif`, `factory_demo.mp4`) persist automatically to `/content/drive/MyDrive/factory_video_vlm`.

---

## Benchmark Results (Populate After Colab GPU Run)

Paste the Markdown output printed by Cell 6 (`results/benchmark_table.md`) below, along with `results/confusion_matrix.png`, `results/risk_coverage.png`, and `results/factory_demo.gif`:

| Model Variant | Overall Acc (%) | Macro-F1 (%) | Look-Alike Acc (%) | JSON Valid (%) | Peak VRAM (GB) | Mean Latency (ms) | Throughput (clips/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_bf16` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `finetuned_bf16` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `finetuned_int4` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
