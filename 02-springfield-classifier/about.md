# The Springfield classification — report

*English version of the 2026 rerun report (original in Russian: [about-ru.pdf](about-ru.pdf)); code: [01-springfield-classifier.ipynb](01-springfield-classifier.ipynb); Kaggle rerun materials: [kaggle-run6/](kaggle-run6/).*

## Problem

Classify frames from *The Simpsons* into 42 characters and produce course test
predictions (`my_springfield_submission.csv`, 4,432 rows).

## Method (as in the course baseline)

- Backbone: EfficientNet-b2 (`efficientnet_pytorch`), ImageNet weights.
- Two stages:
  1. **Feature extraction** — 5 epochs, batch 128, all layers frozen, only the new
     fully-connected head trains;
  2. **Fine-tuning** — 20 epochs, batch 64, all layers unfrozen.
- AdamW, `StepLR(step_size=3, gamma=0.5)`, cross-entropy, seed 42,
  early stopping `patience=5` (never triggered).
- Validation split: 20% of train, stratified; rare classes oversampled to ≥100 images.

## 2026 clean-room rerun

- Environment: torch 2.2.2; device chosen by code — CUDA on Kaggle, MPS locally
  (GPU-only policy).
- Dataset for this rerun: Kaggle `jfgm2018/the-simpsons-dataset-compilation-49-characters`
  (all 42 needed classes present); split: 24,827 train / 4,432 test (`seed 42`).
- Platform: Kaggle GPU session `dl2021-springfield-gpu-run6` (P100; kernel sources
  under [kaggle-run6/](kaggle-run6/)): feature extraction 44 min, fine-tuning 140 min.
- Per-epoch resume snapshots and phase flags (`models/sf-resume-*`) make an interrupted
  run continue rather than restart.

## Results

| Metric | Value |
|---|---|
| Final validation accuracy (epoch 21) | **0.9861** |
| F1 (weighted, 20-sample validation subsample) | 1.0 |
| Course submission | `my_springfield_submission.csv` (4,432 × 2) |
| Weights | `efficientnet-weights-for-springfield-classification.pth` (30 MB, [Release gpu-2026-12](https://github.com/apkuznetsov/deep-learning-2021/releases/tag/gpu-2026-12)) |

Loss/accuracy curves and prediction grids: *(figures: see about-ru.pdf; the same
data is in the executed notebook and `kaggle-run6/run6-console.log`)*.

## Reproduce

```bash
kaggle kernels push -p 02-springfield-classifier/kaggle-run6   # GPU session
kaggle kernels output apkuznetsov/dl2021-springfield-gpu-run6  # collect artifacts
```

or run `01-springfield-classifier.ipynb` locally on MPS (expect hours; the notebook
resumes from `models/sf-resume-*`).
