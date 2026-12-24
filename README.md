# deep-learning-2021

![lint](https://github.com/apkuznetsov/deep-learning-2021/actions/workflows/lint.yml/badge.svg)
![weights release](https://img.shields.io/github/v/release/apkuznetsov/deep-learning-2021?label=weights)
![python 3.10](https://img.shields.io/badge/python-3.10-blue)
![tensorflow 2.15](https://img.shields.io/badge/tensorflow-2.15-orange)
![pytorch 2.2](https://img.shields.io/badge/pytorch-2.2-EE4C2C)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

🌐 [Русская версия](README-ru.md) · Full reproduction walkthrough: [reproduction.md](reproduction.md)

Deep-learning course projects (2021), refactored and re-run in 2026: image
classification, image captioning, time-series forecasting — plus method/architecture
notes. Every project is a self-contained Jupyter notebook (or a short pipeline of
them) with a report.

## What's inside and why

| Project | Task | Report | Key result (2026 rerun) |
|---|---|---|---|
| `01-dog-breed-classifier` | Stanford Dogs, 120 breeds | [about.md](01-dog-breed-classifier/about.md) | DenseNet121 val_acc **0.8597** |
| `02-springfield-classifier` | The Simpsons, 42 characters | [about.md](02-springfield-classifier/about.md) | EfficientNet val_acc **0.9861** (Kaggle GPU) |
| `03-image-caption-generator` | Flickr30k image captioning (Russian) | [about.md](03-image-caption-generator/about.md) | BLEU-1 **0.5601** (vgg16-2/model-6, Kaggle GPU) |
| `04-stock-forecasting` | Bitcoin daily series | [about.md](04-stock-forecasting/about.md) | baseline + MAE table in the notebook |
| `05-methods`, `06-nets` | method notes | — | verified by headless runs |

This repository is a learning artifact: each notebook documents a method end-to-end
(data prep, training, evaluation, demos) and is meant to be re-run, not just read.

## Quickstart

macOS on Apple Silicon, Python 3.10 (`uv`):

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install tensorflow==2.15.1 tensorflow-metal==1.2.0   # GPU stack, see policy below
./scripts/smoke.sh                                          # TF-GPU / MPS / tokenizer / kernel dl2021gpu
```

**GPU policy (2026-12):** all neural-network training runs on GPU — Apple Silicon via
`tensorflow-metal` (pinned to TF 2.15.1 + metal 1.2.0) or torch MPS, or a cloud GPU
(Kaggle). CPU training is disallowed; classical-ML baselines (CatBoost, sklearn) are
documented exceptions. Heavy runs use resume guards (checkpoints + per-epoch history),
so an interrupted run resumes instead of restarting from scratch.

Data locations are configured through environment variables — `DL2021_DATA`,
`DL2021_MODELS`, `DL2021_FEATURES` — read in the first cell of each notebook; raw
datasets go to `data/` (gitignored), and downloads are scripted in `scripts/` (see the
[Russian data table](reproduction-ru.md#данные) for sources).

## Example run

A self-contained notebook (downloads MNIST on first run):

```bash
jupyter nbconvert --to notebook --inplace --execute \
  --ExecutePreprocessor.kernel_name=dl2021gpu 06-nets/mnist-comparison.ipynb
```

The captioning pipeline (image features → models → BLEU → demos):

```mermaid
flowchart LR
  A[flickr30k images\ndata/flickr-images-30k] --> B[14-prepare-data\n12k subset, ru captions]
  B --> C[21-build-models\nvgg16 / inception ×2 families]
  C --> D[22-evaluate-models\nBLEU 1-4, csv/bleu-results.csv]
  D --> E[24-check / 31-use\nbest-model demos]
```

The Springfield rerun ran on a free Kaggle GPU (P100) with per-epoch resume snapshots;
the exact kernel source and metadata are committed under
[`02-springfield-classifier/kaggle-run6/`](02-springfield-classifier/kaggle-run6/) and
can be reproduced with `kaggle kernels push -p 02-springfield-classifier/kaggle-run6`.

The captioning chain (21→22→23→24→31, plus a K14 helper that rebuilds the 12k image
subset and caption pickles) reruns entirely on free Kaggle GPUs from public sources
only: the `eeshawn/flickr30k` dataset and this repo at the pinned commit — no datasets
are uploaded. Executed notebooks, kernel sources and metadata live in
[`03-image-caption-generator/kaggle-run1/`](03-image-caption-generator/kaggle-run1/).

Model weights (`.h5`, `.pth`) are not versioned; the full 2026-12 set (7 assets, ~965 MB;
sha256 and provenance in the release notes) is published as
**[Release gpu-2026-12](https://github.com/apkuznetsov/deep-learning-2021/releases/tag/gpu-2026-12)**.
Caption `bleu-*.h5` weights come from the Kaggle run and belong to its VGG16 feature space —
pair them with the Kaggle extractor stack (details in
[`03-image-caption-generator/about.md`](03-image-caption-generator/about.md)); a full local
21→31 rerun under the lock file is self-consistent but yields its own feature space.

## Gallery

Summary cards from the 2026 reruns, regenerated from the executed notebooks with
`scripts/render_readme_images.py`:

![dogs](01-dog-breed-classifier/about.png)
![springfield](02-springfield-classifier/about.png)
![caption demo](03-image-caption-generator/images/readme-1.png)

## Project structure

```
01-dog-breed-classifier/   notebooks 01-creating-model, 02-using-model + report
02-springfield-classifier/ notebook + label-encoder.pkl + about.md/about-ru.pdf + kaggle-run6/ (executed rerun)
03-image-caption-generator/ notebooks 11–14 (historical data prep), 21–24, 31 (pipeline, executed on Kaggle), csv/ (tracked captions + bleu results), kaggle-run1/ (executed rerun)
04-stock-forecasting/      notebook + report
05-methods/                batch-norm, CatBoost, fully-connected emulation, k-NN notes
06-nets/                   mnist-comparison, net-elastic notes
scripts/                   smoke.sh, get_*_data.sh, assemble_stanford_dogs.py,
                           restore_downloads_images.py, gpu_gauntlet.py, check_springfield_coverage.py
data/ models/ features/    runtime artifacts (gitignored)
```

## License

[Apache License 2.0](LICENSE), Copyright 2021 Andrey Kuznetsov. All material, including
the PDF reports, is licensed under Apache-2.0.
