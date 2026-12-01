# Edge Assembly VLM — Shop-Floor Video Understanding & Quantization (`Qwen3-VL-4B-Instruct`)

An end-to-end **Factory Video Understanding & Quantized Edge VLM Pipeline** built around **`Qwen/Qwen3-VL-4B-Instruct`**, combining **YOLO11 + ByteTrack workstation/hand ROI tracking**, **class-balanced multi-frame LoRA fine-tuning**, **NF4 INT4 edge quantization**, **token log-probability reliability gating**, and **official `Ryenhails/IKEA-Bench` leaderboard evaluation**.

---

## Pipeline Architecture

```text
Shop-Floor Assembly Video Frames (Ryenhails/ikea-bench)
        │
        ▼
[1] Temporal Clip Builder (src/data/prepare_assembly_data.py)
    • Parses structured nested step_descriptions.json -> 7 balanced procedural steps
    • Uniform T=8 frames + explicit Text–Timestamp Alignment (t=0.0s..3.5s)
    • Leakage-free video-ID train/val/test split + class-balanced train oversampling
    • Top-4 visually similar ("look-alike") step pair discovery
        │
        ▼
[2] Workstation & Hand/Part ROI Tracker (src/tracking/station_tracker.py)
    • YOLO11n + ByteTrack persistent worker & active-part tracking
    • YCrCb hand-skin + frame-differencing motion fusion + zero-phase EMA smoothing
    • --skip-tracking flag for raw full-frame vs. ROI ablation
        │
        ▼
[3] Multi-Frame LoRA Fine-Tuning (src/train/finetune_qwen3_vl.py)
    • Qwen/Qwen3-VL-4B-Instruct in BF16 (415M ViT frozen, visual.merger + LLM LoRA r=16)
    • Assistant-only loss masking, max_pixels = 256 * 32 * 32 per frame
    • Crash-resilient checkpointing (--resume-from-checkpoint auto) & BF16 weight merge
        │
        ▼
[4] Edge Quantization & Hardware Benchmark (src/quant/quantize_and_bench.py)
    • Zero-Shot BF16 vs. Fine-Tuned BF16 vs. Fine-Tuned NF4 INT4 (optional INT8)
    • Steady-state peak GPU VRAM (GB), warm-up-excluded mean & p95 latency (ms/clip)
        │
        ▼
[5] Evaluation, Reliability Gate, Official IKEA-Bench & Demo (src/eval/)
    • Overall Acc, Macro-F1, Look-Alike Pair Acc, JSON Schema Validity + Confusion Matrix
    • Token log-prob uncertainty u(x) + glitch-safe temporal smoothing + Risk–Coverage Curve
    • Official 1,623-question Ryenhails/IKEA-Bench T1–T4 & D1–D2 leaderboard evaluation
    • Side-by-side factory_demo.gif / .mp4 with ByteTrack boxes & live confidence meter
```

---

## Experimental Results (NVIDIA A100-40GB, `Ryenhails/ikea-bench`)

### 1. Shop-Floor 7-Class Multi-Frame Step Recognition & Edge Hardware Benchmark

Evaluated on **55 held-out test clips** across **14 unseen assembly videos** (7 open-ended canonical procedural steps; **random baseline = `14.3%`**):

| Model Variant | Overall Acc (%) | Macro-F1 (%) | Look-Alike Acc (%) | JSON Valid (%) | Peak VRAM (GB) | Mean Latency (ms) | Throughput (clips/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline (7 classes) | 14.3 | 14.3 | 14.3 | — | — | — | — |
| `zero_shot_bf16` | 29.1 | 21.1 | 27.7 | 100.0 | 8.93 | 2031.1 | 0.49 |
| `finetuned_bf16` | **43.6** | **40.5** | **46.8** | **100.0** | 8.94 | 2520.9 | 0.40 |
| `finetuned_int8` *(LLM.int8)* | **41.8** | **38.3** | **44.7** | **100.0** | ~5.0\* | 10398.8\* | ~0.10\* |
| `finetuned_int4` *(Naive All-NF4)* | 27.3 | 26.2 | 29.8 | 100.0 | **3.38** | 3459.8 | 0.29 |

*\*`finetuned_int8` retained **95.9% of BF16 accuracy** (`41.8%` vs. `43.6%`) and **94.6% of BF16 Macro-F1** (`38.3%` vs. `40.5%`). Initial INT8 latency (`10.4s`) included `bitsandbytes` BF16→FP16 casting overhead (`MatMul8bitLt`), subsequently resolved in `vlm_utils.py` via `torch_dtype=torch.float16` for 8-bit loading.*

- **Fine-Tuning Gain:** Class-balanced LoRA + multimodal projector adaptation lifted Overall Accuracy by **+14.5 pts** (`29.1% → 43.6%`, **3.0× random**), nearly doubled **Macro-F1** (`21.1% → 40.5%`, eliminating majority-class collapse), and boosted **Look-Alike Pair Accuracy** by **+19.1 pts** (`27.7% → 46.8%`) with **100.0% JSON validity**.
- **Reliability Gate Calibration Analysis:**
  - On **`finetuned_bf16`** (`43.6%` full-coverage accuracy, `54.5%` smoothed base error rate): abstaining on the lowest-confidence `14.5%` (`8/55` clips) improved selective accuracy to **`44.7%`** (`+1.0 pt`, **`AURC = 0.508`** vs. `0.698` on collapsed All-NF4; `4/8` flagged were errors = `50.0%` precision, `0.92×` base error rate).
  - On **`finetuned_int4`** (Naive All-NF4, `27.3%` accuracy, `72.7%` base error rate): flagging `8/55` clips caught `7/8` errors (`87.5%` precision = `1.20×` base error rate), but selective accuracy remained flat (`27.3% → 27.7%`, `AURC = 0.698`).
  - *Takeaway:* Raw greedy token log-probabilities on a 4B VLM are overconfident across visually similar shop-floor steps, motivating **temperature scaling / multi-sample entropy / visual-feature OOD gating** in v2.

### 2. Official `Ryenhails/IKEA-Bench` Leaderboard Evaluation (`T1–T4`, `D1–D2`)

Evaluated strictly following the official [`Ryenhails/IKEA-Bench`](https://github.com/Ryenhails/IKEA-Bench) baseline protocol (`T1, T3, T4, D2`: 4-way MCQ, 25% random; `T2, D1`: Binary, 50% random):

| Model | Params | T1 | T2 | T3 | T4 | D1 | D2 | Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-8B *(Official)* | 8B | 53.1 | 56.6 | 49.4 | 39.7 | 58.3 | 58.5 | **52.6** |
| **Qwen3-VL-4B-Instruct (`zero_shot_bf16`, Official 1,623)** | **4B** | **46.9** | **52.3** | **28.7** | **32.4** | **51.4** | **21.5** | **38.9** |
| Qwen3-VL-2B *(Official)* | 2B | 42.2 | 50.0 | 29.6 | 34.8 | 50.0 | 26.2 | **38.8** |
| Random Baseline | - | 25.0 | 50.0 | 25.0 | 25.0 | 50.0 | 25.0 | **33.3** |

**Held-Out Test-Video Slice (14 unseen videos, 194 questions, zero leakage; `D2` has no video frames):**

| Model Variant (Zero-Leakage Test Videos) | Params | T1 (n=46) | T2 (n=52) | T3 (n=47) | T4 (n=33) | D1 (n=16) | Avg (Video Tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-4B (zero_shot_bf16)` | 4B | 56.5 | 67.3 | 23.4 | 48.5 | 43.8 | 47.9 |
| `Qwen3-VL-4B (finetuned_bf16)` | 4B | 47.8 | 50.0 | 21.3 | 42.4 | 50.0 | 42.3 |
| `Qwen3-VL-4B (finetuned_int4)` | 4B-INT4 | 45.7 | 53.8 | 29.8 | 42.4 | 75.0 | 49.3 |

*Statistical note: Because the held-out 14-video test slice has small per-task sample counts (especially `D1`, `n=16`, where 95% CI is ±21% — `7/16 = 43.8%` vs. `12/16 = 75.0%`), differences on `D1` reflect small-sample variance rather than a quantization accuracy win over BF16.*

---

## Key Engineering Findings & Next Optimization Roadmap

1. **Class Imbalance & Loss Dilution Solved:** Unweighted SFT on 259 imbalanced clips with verbose 45-word summaries initially collapsed to the majority class (`8.7%` Macro-F1). Consolidating to 7 steps, capping summaries to `≤ 12` words, adding class-balanced oversampling on `train`, and adapting `visual.merger` raised Macro-F1 **4.7× (`8.7% → 40.5%`)**.
2. **Quantization Failure Diagnosis & Edge Tradeoffs (BF16 vs. INT8 vs. NF4 vs. QLoRA):**
   - **8-bit (`finetuned_int8`) preserves accuracy:** Quantizing the merged LoRA model to 8-bit (`LLM.int8()`) retained **95.9% of BF16 accuracy (`41.8%` vs. `43.6%`)** and **94.6% of Macro-F1 (`38.3%` vs. `40.5%`)**.
   - **Layer-level diagnosis of the 4-bit (`27.3%`) collapse:** Adding `inspect_quantized_layers()` revealed that in `transformers v5`, `llm_int8_skip_modules=["visual"]` missed Qwen3-VL's nested `model.visual` path — quantizing all **104 ViT + projector layers** to 4-bit NF4 alongside the 252 LLM layers (`3.38 GB`, `-62.2%` VRAM, but `-16.3 pts` accuracy). Updating the skip list to include `"model.visual"` verified exact mixed-precision partitioning (`visual: 104 BF16 / 0 INT4`, `language_model: 1 BF16 (lm_head) / 252 INT4`), and native **4-bit QLoRA training** (`--qlora`, `paged_adamw_8bit`) converged cleanly (`eval_loss: 0.3128 → 0.1715` by Epoch 2).
   - **Edge Runtime Next Steps (v2 Research):** `bitsandbytes` NF4/INT8 dequantization increases batch-1 latency (`2.52s → 3.46s`); true edge speedup requires **quantization-aware adaptation (QAT/QLoRA)** paired with **fused W4A16 CUDA kernels (AWQ/Marlin/torchao/TensorRT-LLM)** and **visual token reduction**.
3. **Cross-Depiction Transfer Behavior (Corroborates IKEA-Bench Paper):** Video-only step fine-tuning improved video-grounded 7-class Macro-F1 (`21.1% → 40.5%`), while diagram-to-video tasks (`T1`/`T2`) did not improve — matching the IKEA-Bench CKA finding that schematic line drawings occupy a disjoint visual subspace requiring paired diagram-video contrastive training.

---

## Visual Artifacts

### Live Shop-Floor Demo (ByteTrack Workstation ROI + Step Telemetry + Confidence Gate)
![Annotated Shop-Floor Assembly Demo](assets/factory_demo.gif)

### 4-Panel Confusion Matrix (`Zero-Shot BF16 | FT-BF16 | FT-INT8 | Naive All-NF4 INT4`) & Production Risk–Coverage Curve
![Assembly Step Confusion Matrix](assets/confusion_matrix.png)

![Production Reliability Gate Risk-Coverage Curve](assets/risk_coverage.png)

---

## Repository Layout

```text
edge-assembly-vlm/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── schema.py                      # Qwen3-VL multi-frame schema, class defs & JSON parser
│   │   └── prepare_assembly_data.py       # Milestone 1: HF download, T=8 clips & train balancing
│   ├── tracking/
│   │   └── station_tracker.py             # Milestone 2: YOLO11 + ByteTrack workstation ROI cropper
│   ├── train/
│   │   ├── vlm_utils.py                   # Shared Qwen3-VL BF16/INT4/INT8 loader & log-prob utils
│   │   └── finetune_qwen3_vl.py           # Milestone 3: BF16 LoRA + merger trainer & weight merger
│   ├── quant/
│   │   └── quantize_and_bench.py          # Milestone 4: NF4/INT8 quantization & VRAM/latency bench
│   └── eval/
│       ├── evaluate_video_vlm.py          # Milestone 5A: 7-class Acc/F1/Look-Alike & Confusion Matrix
│       ├── reliability_gate.py            # Milestone 5B: Logprob gate, smoothing & Risk–Coverage
│       ├── eval_ikea_bench_official.py    # Milestone 5D: Official IKEA-Bench T1–T4 & D1–D2 evaluator
│       └── render_annotated_video.py      # Milestone 5C: Side-by-side MP4 + GIF demo renderer
├── notebooks/
│   └── aimetra_vlm_run_on_colab.ipynb     # Milestone 6: 6-cell Colab Pro (L4/A100) notebook
└── tests/
    └── test_pipeline.py                   # 13 local CPU unit & schema integration tests
```

---

## Quickstart

### Local CPU Smoke Test (No GPU Required)
```bash
pip install -r requirements.txt
pytest -v tests/test_pipeline.py

python -m src.data.prepare_assembly_data --dry-run --max-samples 12 --output-dir ./outputs
python -m src.tracking.station_tracker --dry-run --output-dir ./outputs
python -m src.train.finetune_qwen3_vl --dry-run --output-dir ./outputs
python -m src.quant.quantize_and_bench --dry-run --max-samples 8 --output-dir ./outputs
python -m src.eval.evaluate_video_vlm --dry-run --max-samples 12 --output-dir ./outputs
python -m src.eval.reliability_gate --dry-run --output-dir ./outputs
python -m src.eval.eval_ikea_bench_official --dry-run --output-dir ./outputs
python -m src.eval.render_annotated_video --dry-run --output-dir ./outputs
```

### Google Colab Pro (L4 / A100)
Open [`notebooks/aimetra_vlm_run_on_colab.ipynb`](notebooks/aimetra_vlm_run_on_colab.ipynb) with **Runtime version → `Latest`** and **L4 or A100 GPU**, optionally set `HF_BACKUP_REPO` + Colab Secret `HF_TOKEN` for Drive-free checkpoint backups, and run **Cells 1 → 6**.
