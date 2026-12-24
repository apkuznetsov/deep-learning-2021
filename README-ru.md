# Нейронные сети глубокого обучения

![lint](https://github.com/apkuznetsov/deep-learning-2021/actions/workflows/lint.yml/badge.svg)
![weights release](https://img.shields.io/github/v/release/apkuznetsov/deep-learning-2021?label=weights)
![python 3.10](https://img.shields.io/badge/python-3.10-blue)
![tensorflow 2.15](https://img.shields.io/badge/tensorflow-2.15-orange)
![pytorch 2.2](https://img.shields.io/badge/pytorch-2.2-EE4C2C)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

🌐 English: [README.md](README.md) · Полное руководство по воспроизведению: [reproduction-ru.md](reproduction-ru.md) / [reproduction.md](reproduction.md)

Учебные проекты курса по глубокому обучению (2021), отрефакторенные и перепрогнанные
в 2026: классификация изображений, генерация подписей, прогноз временных рядов — плюс
конспекты по методам и архитектурам. Каждый проект — самодостаточный Jupyter-ноутбук
(или короткая связка ноутбуков) с отчётом.

## Что внутри и зачем

| Проект | Задача | Отчёт | Ключевой результат (перепрогон 2026) |
|---|---|---|---|
| `01-dog-breed-classifier` | Stanford Dogs, 120 пород | [about.md](01-dog-breed-classifier/about.md) | DenseNet121 val_acc **0.8597** |
| `02-springfield-classifier` | «Симпсоны», 42 персонажа | [about.md](02-springfield-classifier/about.md) | EfficientNet val_acc **0.9861** (Kaggle GPU) |
| `03-image-caption-generator` | Flickr30k, подписи к изображениям (рус.) | [about.md](03-image-caption-generator/about.md) | BLEU-1 **0.5601** (vgg16-2/model-6, Kaggle GPU) |
| `04-stock-forecasting` | Дневной ряд Bitcoin | [about.md](04-stock-forecasting/about.md) | базовый прогноз + таблица MAE в ноутбуке |
| `05-methods`, `06-nets` | конспекты методов | — | проверены headless-прогонами |

Этот репозиторий — учебный артефакт: каждый ноутбук документирует метод от начала до
конца (подготовка данных, обучение, оценка, демо) и рассчитан на перезапуск, а не
только на чтение.

## Быстрый старт

macOS на Apple Silicon, Python 3.10 (`uv`):

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install tensorflow==2.15.1 tensorflow-metal==1.2.0   # GPU-стек, см. политику ниже
./scripts/smoke.sh                                          # TF-GPU / MPS / tokenizer / ядро dl2021gpu
```

**Политика GPU (2026-12):** любое обучение нейросетей выполняется на GPU — Apple
Silicon через `tensorflow-metal` (стек закреплён: TF 2.15.1 + metal 1.2.0) либо torch
MPS, или облачный GPU (Kaggle). Обучение на CPU запрещено; классические ML-базлайны
(CatBoost, sklearn) — задокументированные исключения. Тяжёлые прогоны используют
resume-гарды (чекпойнты + по-эпоховая история): прерванный прогон продолжается, а не
начинается заново.

Пути к данным настраиваются через переменные окружения — `DL2021_DATA`,
`DL2021_MODELS`, `DL2021_FEATURES`, — которые читаются в первой ячейке каждого
ноутбука; сырые датасеты кладутся в `data/` (игнорируется), загрузки скриптованы в
`scripts/` (источники — в таблице [Данные](reproduction-ru.md#данные)).

## Пример прогона

Самодостаточный ноутбук (сам скачивает MNIST при первом запуске):

```bash
jupyter nbconvert --to notebook --inplace --execute \
  --ExecutePreprocessor.kernel_name=dl2021gpu 06-nets/mnist-comparison.ipynb
```

Пайплайн капшенов (фичи изображений → модели → BLEU → демо):

```mermaid
flowchart LR
  A[flickr30k images\ndata/flickr-images-30k] --> B[14-prepare-data\n12k-подмножество, русские подписи]
  B --> C[21-build-models\nvgg16 / inception ×2 семейства]
  C --> D[22-evaluate-models\nBLEU 1-4, csv/bleu-results.csv]
  D --> E[24-check / 31-use\nдемо на лучшей модели]
```

Перепрогон Springfield выполнялся на бесплатном GPU Kaggle (P100) с по-эпоховыми
resume-снимками; точные исходники ядра и метаданные закоммичены в
[`02-springfield-classifier/kaggle-run6/`](02-springfield-classifier/kaggle-run6/) и
воспроизводятся командой `kaggle kernels push -p 02-springfield-classifier/kaggle-run6`.

Цепочка капшенов (21→22→23→24→31 плюс утилита K14, пересобирающая 12k-подмножество
картинок и pickle-словари подписей) целиком перепрогоняется на бесплатных GPU Kaggle
только из публичных источников: датасет `eeshawn/flickr30k` и этот репозиторий на
закреплённом коммите — датасеты на Kaggle не загружаются. Исполненные ноутбуки,
исходники ядер и метаданные лежат в
[`03-image-caption-generator/kaggle-run1/`](03-image-caption-generator/kaggle-run1/).

Веса моделей (`.h5`, `.pth`) не версионируются; полный набор 2026-12 (7 ассетов,
~965 МБ; sha256 и провенанс в описании релиза) опубликован как
**[Release gpu-2026-12](https://github.com/apkuznetsov/deep-learning-2021/releases/tag/gpu-2026-12)**.
Caption-веса `bleu-*.h5` получены в Kaggle-прогоне и принадлежат его пространству
признаков VGG16 — используйте их со стеком Kaggle-экстрактора (подробности в
[`03-image-caption-generator/about.md`](03-image-caption-generator/about.md)); полный
локальный перепрогон 21→31 по lock-файлу самосогласован, но даёт собственное
пространство признаков.

## Витрина

Сводные карточки перепрогонов 2026, перегенерированные из исполненных ноутбуков через
`scripts/render_readme_images.py`:

![dogs](01-dog-breed-classifier/about.png)
![springfield](02-springfield-classifier/about.png)
![caption demo](03-image-caption-generator/images/readme-1.png)

## Структура проекта

```
01-dog-breed-classifier/   ноутбуки 01-creating-model, 02-using-model + отчёт
02-springfield-classifier/ ноутбук + label-encoder.pkl + about.md/about-ru.pdf + kaggle-run6/ (исполненный перепрогон)
03-image-caption-generator/ ноутбуки 11–14 (историческая подготовка данных), 21–24, 31 (пайплайн, исполнен на Kaggle), csv/ (отслеживаемые подписи + результаты BLEU), kaggle-run1/ (исполненный перепрогон)
04-stock-forecasting/      ноутбук + отчёт
05-methods/                конспекты: batch norm, CatBoost, эмуляция полносвязного слоя, k-NN
06-nets/                   конспекты: mnist-comparison, net-elastic
scripts/                   smoke.sh, get_*_data.sh, assemble_stanford_dogs.py,
                           restore_downloads_images.py, gpu_gauntlet.py, check_springfield_coverage.py
data/ models/ features/    артефакты рантайма (игнорируются)
```

## Лицензия

[Apache License 2.0](LICENSE), Copyright 2021 Andrey Kuznetsov. Весь материал, включая
PDF-отчёты, распространяется под Apache-2.0.
