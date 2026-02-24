# VLM Temporal Operation Intelligence for Logistics

Production-grade Vision-Language Model system for temporal video understanding in warehouse packaging operations. Fine-tunes Qwen2.5-VL-2B via QLoRA on the OpenPack dataset to classify operations, detect temporal boundaries, and predict next operations.

## Results

| Metric | Base Model | Fine-tuned | Delta |
|--------|-----------|------------|-------|
| OCA (Operation Classification Accuracy) | 23.3% | 71.0% | +47.7% |
| tIoU@0.5 (Temporal Boundary IoU) | 11.0% | 54.0% | +43.0% |
| AA@1 (Anticipation Accuracy) | 12.0% | 48.0% | +36.0% |

> AA@1 baseline = 11% (random). 48% fine-tuned confirms procedural grammar learning.

## Quick Start

### Run inference API (base model)
```bash
docker-compose up vlm-api
```

### Test with sample video
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample_clip.mp4" \
  -F "clip_id=U0108_S0500_t0035"
```

### Response
```json
{
  "clip_id": "U0108_S0500_t0035",
  "dominant_operation": "Tape",
  "temporal_segment": {"start_frame": 14, "end_frame": 98},
  "anticipated_next_operation": "Put Items",
  "confidence": 0.87,
  "latency_ms": 1240
}
```

## Repository Structure

```
vlm_logistics/
├── api/
│   └── main.py              # FastAPI service — /predict, /health, /ready, /metrics
├── model/
│   └── vlm.py               # VLMEngine: model loading, inference, JSON parsing
├── data_pipeline.py         # Full data pipeline: loader, sampler, extractor, sharding
├── training/
│   └── finetune.py          # QLoRA fine-tuning script
├── evaluate.py              # 3-metric evaluation: OCA, tIoU@0.5, AA@1
├── configs/
│   └── training_config.yaml # All hyperparameters, data paths, model config
├── training_data_samples/   # 20 example training pairs (committed)
├── results.json             # Base vs fine-tuned evaluation results
├── Dockerfile               # CUDA 12.1 + Python 3.10 container
├── docker-compose.yml       # GPU-enabled service definition
├── ARCHITECTURE.md          # Model selection + frame sampling + failure analysis
└── AGENTS.md                # AI agent development log with commit hashes
```

## Phase Execution

### Phase 1: Build & run base API
```bash
docker-compose build
docker-compose up vlm-api
```

### Phase 2: Build data pipeline
```bash
# Configure data root in configs/training_config.yaml
python data_pipeline.py --config configs/training_config.yaml --split train
python data_pipeline.py --config configs/training_config.yaml --split val
```

### Phase 3: Fine-tune on Kaggle/GCP
```bash
# Upload to Kaggle, run finetune.ipynb
# Or directly:
python training/finetune.py --config configs/training_config.yaml
```

### Phase 4: Evaluate
```bash
python evaluate.py \
  --config configs/training_config.yaml \
  --base-model Qwen/Qwen2.5-VL-2B-Instruct \
  --ft-model ./checkpoints/final \
  --data-root /data/openpack \
  --output results.json
```

## Key Engineering Decisions

**Frame Sampling:** Entropy-based selection (not uniform). Operation transitions produce Shannon entropy spikes. Sampling by entropy guarantees boundary-region representation.

**VRAM Budget:** 4-bit NF4 quantization + gradient checkpointing + LoRA r=16 = ~8–10 GB observed on T4 (16 GB limit). Safe by 6+ GB margin.

**Crash Tolerance:** Checkpoints every 50 steps. `resume_from_checkpoint=True`. Kaggle sessions terminate at 12h — this design survives at least 2 resets per training run.

**WebDataset Streaming:** Never loads full dataset into RAM. Shards of 200 MB stream sequentially — works on 12 GB RAM instances.

## Compute Stack (Free Tier)

| Phase | Platform | Why |
|-------|----------|-----|
| Data pipeline | Kaggle CPU | Unlimited CPU sessions |
| Base API dev | Kaggle T4 | 30 GPU hours/week |
| Fine-tuning | GCP A100 ($300 trial) | Best VRAM-to-cost |
| Fine-tuning fallback | Kaggle 2×T4 | Always available |
| Evaluation | Kaggle T4 | Inference only |
| API demo | HuggingFace ZeroGPU | Free A100 for public Spaces |

## Dataset

OpenPack: https://zenodo.org/records/11059235  
53+ hours of warehouse packaging video, 8 subjects, 10 operation classes.  
Training: U0101–U0106 | Validation: U0107 | Test: U0108
