# Нейронные сети глубокого обучения

Учебные проекты курса по глубокому обучению (2021): классификация изображений, генерация подписей,
прогноз временных рядов — и ноутбуки-конспекты по методам и архитектурам.

## Проекты

### 01. Классификация пород собак

Отчёт: [01-dog-breed-classifier/about.pdf](01-dog-breed-classifier/about.pdf)

![](01-dog-breed-classifier/about.png)

### 02. Классификация Спрингфилда

Отчёт: [02-springfield-classifier/](02-springfield-classifier/) — ноутбук `01-springfield-classifier.ipynb`.
Файл `submission.csv` — итоговая посылка задания (preds на тестовом наборе курса), остальные артефакты —
веса и `label-encoder.pkl` (энкодер персонажей; используется для сопоставления классов).

![](02-springfield-classifier/about.png)

### 03. Порождение подписей к изображениям

Отчёт: [03-image-caption-generator/about.pdf](03-image-caption-generator/about.pdf)

![](03-image-caption-generator/images/readme-1.png)
![](03-image-caption-generator/images/readme-2.png)
![](03-image-caption-generator/images/readme-3.png)
![](03-image-caption-generator/images/readme-4.png)
![](03-image-caption-generator/images/readme-5.png)

### 04. Прогноз временных рядов

Отчёт: [04-stock-forecasting/about.pdf](04-stock-forecasting/about.pdf)

## Конспекты

- `05-methods/` — методы: [batch norm](05-methods/method-batch-norm.ipynb),
  [CatBoost](05-methods/method-catboost.ipynb), [эмуляция полносвязного слоя](05-methods/method-fully-connected-emulation.ipynb),
  [k-NN](05-methods/method-knn.ipynb).
- `06-nets/` — архитектуры: [эластичная сетка / L1-L2](06-nets/net-elastic.ipynb) и MNIST:
  `mnist-comparison.ipynb` — сравнение простой сети, LeNet-5 и версии с batch norm
  (ранее три отдельных ноутбука курса).

## Данные

Исходные датасеты в репозиторий не кладём (большой объём / условия распространения):

| Проект | Данные | Источник |
|---|---|---|
| 01 | Stanford Dogs | http://vision.stanford.edu/aditya86/ImageNetDogs/ |
| 02 | Кадры «Симпсонов» (42 персонажа) | https://www.kaggle.com/datasets/kostastokis/simpsons-faces — `bash scripts/get_springfield_data.sh`, затем проверка покрытия: `python scripts/check_springfield_coverage.py data` |
| 03 | Flickr30k, переводы подписей | https://shannon.cs.illinois.edu/DenotationGraph/ ; готовые CSV — в `03-image-caption-generator/csv/` |
| 04 | Bitcoin daily 2018–2021 | https://www.kaggle.com/ahmedadam415/digital-currency-time-series |
| 05 | Covertype | http://archive.ics.uci.edu/ml/datasets/Covertype (в `method-knn.ipynb` ссылки на скачивание в коде нет — файл кладётся руками) |

Скачанное — в `data/` (игнорируется).

## Артефакты моделей

Веса и предвычисленные признаки (`*.h5`, `*.pth`, `*.pkl` кроме энкодеров из белого списка) не версионируются:
скрипты ноутбуков читают их из `models/` и `features/`. Публикация — GitHub Releases (ссылки появятся после
перепрогона).

## Воспроизведение

## Быстрый старт

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# GPU-стек TF (обязателен, см. «Политика GPU» ниже):
uv pip install tensorflow==2.15.1 tensorflow-metal==1.2.0
./scripts/smoke.sh
```

Ноутбуки открываются из Jupyter; автономные (05/06) исполняются и headless на GPU-ядре:
`jupyter nbconvert --to notebook --inplace --execute --ExecutePreprocessor.kernel_name=dl2021gpu 06-nets/mnist-comparison.ipynb`.

## Политика GPU (с 24.12.2026)

Все нейросетевые обучения выполняются **только на GPU Apple Silicon**: TensorFlow — через
`tensorflow-metal` (стек заморожен на TF 2.15.1 + metal 1.2.0 — более новых релизов плагина
нет, `tf-mlx-plugin` недоступен), PyTorch — через MPS. CPU-обучения запрещены.

* Воспроизводимость окружения: `requirements-gpu-lock.txt` (uv pip freeze GPU-стека).
* Ядро: `python -m ipykernel install --user --name dl2021gpu`.
* Приёмка окружения перед тяжёлыми прогонами — `scripts/gpu_gauntlet.py` (стадии G2–G7:
  conv+BN, imagenet-бэкенды, реальный fine-tune, LSTM-генератор, round-trip чекпойнтов,
  конкурентность). Все стадии должны дать PASS.
* **Исключения (non-neural baselines, утверждены):** `method-catboost` (CatBoost GPU = только
  CUDA) и `method-knn` (sklearn, GPU-хода нет) — остаются CPU-вычислениями классических
  методов; это не нейросетевое обучение и в политику не входит.
* Провенанс артефактов: `01` (densenet/vgg16), `21–24/31` (caption), `04-stock`,
  `net-elastic` получены **до** смены политики (CPU, 23–24.12.2026) и помечены здесь;
  `alexnet`-стадия `01`, `02-using-model` и `02-springfield` перепрогнаны на GPU
  (Metal / MPS) с гардами перезапуска (checkpoint+history/phase-флаги).
  Фронт `02-springfield` финально перепрогнан на **Kaggle GPU** (сессия
  `dl2021-springfield-gpu-run6`, 24.12.2026): fine-tune 21 эпоха, val_acc 0.9861;
  артефакты (`*.pth` в Releases-лист, `my_springfield_submission.csv`,
  консольный лог `kaggle-run6/run6-console.log`) в репозитории/clone. Экспорт
  исполненного HTML Kaggle падал на `KeyError('state')` — корневая причина: мёртвый
  colab-блок `metadata.widgets` без ключа `state` в исходном ноутбуке 2021. Вычищен;
  исполненная версия run6 интегрирована в `01-springfield-classifier.ipynb`
  (16 output-ячеек: сплит 24827/4432, 5+20 эпох, финальная `val_acc 0.9861`, plots),
  полная копия — `kaggle-run6/dl2021-springfield-gpu-run6-executed.ipynb`.
* GPU-тайминги (M5, 16 ГБ): fine-tune densenet 60 шагов ≈ 25 c (CPU ≈ 27 мин/эпоха, ~×60);
  02-using-model — 4 мин; очереди с гардами больше не теряют прогресс при падении процесса.

## Лицензия

Код и ноутбуки — [Apache License 2.0](LICENSE), Copyright 2021 Andrey Kuznetsov.
Весь материал репозитория, включая PDF-отчёты, распространяется под Apache-2.0.
