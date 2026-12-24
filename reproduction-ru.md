# Нейронные сети глубокого обучения

![lint](https://github.com/apkuznetsov/deep-learning-2021/actions/workflows/lint.yml/badge.svg)
![weights release](https://img.shields.io/github/v/release/apkuznetsov/deep-learning-2021?label=weights)
![python 3.10](https://img.shields.io/badge/python-3.10-blue)
![tensorflow 2.15](https://img.shields.io/badge/tensorflow-2.15-orange)
![pytorch 2.2](https://img.shields.io/badge/pytorch-2.2-EE4C2C)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

🌐 Этот документ по-английски: [reproduction.md](reproduction.md) · Краткие версии: [README.md](README.md) / [README-ru.md](README-ru.md).

Учебные проекты курса по глубокому обучению (2021): классификация изображений, генерация подписей,
прогноз временных рядов — и ноутбуки-конспекты по методам и архитектурам.

## Проекты

### 01. Классификация пород собак

Отчёт: [01-dog-breed-classifier/about-ru.pdf](01-dog-breed-classifier/about-ru.pdf)

![](01-dog-breed-classifier/about.png)

### 02. Классификация Спрингфилда

Отчёт: [02-springfield-classifier/about-ru.pdf](02-springfield-classifier/about-ru.pdf) (2026-12;
сгенерирован `scripts/render_springfield_report.py` по исполненному ноутбуку Kaggle-run6).
Основной артефакт курса — ноутбук `01-springfield-classifier.ipynb`; `submission.csv` —
итоговый файл предсказаний на тестовом наборе курса. Остальные артефакты — веса и
`label-encoder.pkl` (энкодер персонажей, сопоставляет классы с именами).

![](02-springfield-classifier/about.png)

### 03. Порождение подписей к изображениям

Отчёт: [03-image-caption-generator/about-ru.pdf](03-image-caption-generator/about-ru.pdf)

![](03-image-caption-generator/images/readme-1.png)
![](03-image-caption-generator/images/readme-2.png)
![](03-image-caption-generator/images/readme-3.png)
![](03-image-caption-generator/images/readme-4.png)
![](03-image-caption-generator/images/readme-5.png)

### 04. Прогноз временных рядов

Отчёт: [04-stock-forecasting/about-ru.pdf](04-stock-forecasting/about-ru.pdf)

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
| 01 | Stanford Dogs | http://vision.stanford.edu/aditya86/ImageNetDogs/ — или `bash scripts/get_kaggle_data.sh` (Kaggle-зеркало jessicali9530), затем раскладка: `python scripts/assemble_stanford_dogs.py` (ожидается 120 пород / 20 580 изображений) |
| 02 | Кадры «Симпсонов» (42 персонажа) | https://www.kaggle.com/datasets/kostastokis/simpsons-faces — `bash scripts/get_springfield_data.sh`, затем проверка покрытия: `python scripts/check_springfield_coverage.py data` (ожидается `ПОКРЫТИЕ: 42/42`). Для облачного прогона использован датасет `jfgm2018/the-simpsons-dataset-compilation-49-characters` (42 нужных класса покрываются) — см. `02-springfield-classifier/kaggle-run6/` |
| 03 | Flickr30k, переводы подписей | https://shannon.cs.illinois.edu/DenotationGraph/ (получение картинок — по лицензии проекта, вручную): архив `flickr30k-images` распаковать так, чтобы файлы вида `<id>.jpg` лежали в `data/flickr-images-30k/` плоско, без вложенных каталогов; ноутбук `14-prepare-data.ipynb` отберёт подмножество в `data/flickr-images-12k/` (~11804 файла) по CSV из `03-image-caption-generator/csv/` (они в репозитории) |
| 04 | Bitcoin daily 2018–2021 | https://www.kaggle.com/ahmedadam415/digital-currency-time-series → `data/daily-bitcoin-stock-2018-2021.csv` (`bash scripts/get_kaggle_data.sh` его не качает — только вручную/`kaggle datasets download -d ahmedadam415/digital-currency-time-series`) |
| 05 | Covertype | http://archive.ics.uci.edu/ml/datasets/Covertype (в `method-knn.ipynb` ссылки на скачивание в коде нет — файл укладывается вручную) |

Скачанные данные складываются в `data/` (каталог игнорируется).

## Артефакты моделей

Веса и предвычисленные признаки (`*.h5`, `*.pth`, `*.pkl` — кроме энкодеров из белого списка) не версионируются:
скрипты ноутбуков читают их из `models/` и `features/`. Опубликованы в GitHub Release
**[gpu-2026-12](https://github.com/apkuznetsov/deep-learning-2021/releases/tag/gpu-2026-12)**
(7 ассетов, ~965 МБ; sha256 и провенанс — в описании релиза).

Витринные изображения (about.png, images/readme-*.png) обновлены 24.12.2026 — перерендерены
из исполненных ноутбуков перепрогона: `python scripts/render_readme_images.py`.

## Воспроизведение

Порядок полной проверки работоспособности (все команды — из этого README и шапок скриптов):

1. **Статика (без окружения):** проверки CI-workflow `.github/workflows/lint.yml` воспроизводятся локально:
   `pip install nbformat` → валидация всех `*.ipynb` (ожидается `all notebooks valid`) и
   `git ls-files -i -c --exclude-standard` (ожидается пусто).
2. **Окружение:** раздел «Быстрый старт» ниже. `./scripts/smoke.sh` печатает TF-GPU/MPS/tokenizer и
   регистрирует ядро `dl2021gpu` (именно оно используется во всех командах; на машинах без
   Apple Silicon smoke завершится ошибкой — таково сознательное правило, см. раздел «Политика GPU»).
3. **Данные:** таблица «Данные» выше (01 → assemble_stanford_dogs; 02 → get_springfield_data +
   coverage 42/42; 03 → flickr30k вручную; 04/05 → csv руками).
4. **Приёмка GPU-стека:** `OMP_NUM_THREADS=4 DL2021_DATA=<абсолютный путь к data/>
   python scripts/gpu_gauntlet.py` — все стадии G2–G7 `PASS`, финал `GAUNTLET ALL PASS`.
5. **Автономные ноутбуки** (данные подгружаются сами; ~20 мин на MNIST через MPS):
   `jupyter nbconvert --to notebook --inplace --execute --ExecutePreprocessor.kernel_name=dl2021gpu <файл>`
   — для `06-nets/mnist-comparison.ipynb`, `05-methods/method-batch-norm.ipynb`,
   `05-methods/method-fully-connected-emulation.ipynb`, `06-nets/net-elastic.ipynb`.
   Ожидаемый результат: rc=0, `Writing … bytes`, error-outputs нет (кроме безвредного
   шума импорта TF при версии protobuf, отличной от `requirements-gpu-lock.txt`).
6. **Тяжёлые ноутбуки обучения** (гарды пропускают уже готовые стадии; таймауты задавать щедрые):
   - 03 (caption) — облачный маршрут (использовался в перепрогоне 25.12; только публичные
     источники, датасеты на Kaggle не загружаются): по порядку пушить ядра из
     `03-image-caption-generator/kaggle-run1/` — `dl2021-caption-run1-14` (утилита: собирает
     12k-подмножество и pickle-словари капшенов из `eeshawn/flickr30k` + csv репозитория) →
     `dl2021-caption-gpu-run1-21` (признаки и 4×20 эпох, ~2 ч на T4; финальная ячейка
     перезаписывает чекпойнты без optimizer-слотов) → `...-22` (батчинг BLEU 1-4 +
     автокопия лучших чекпойнтов `bleu-XXXXXXX-<семья>.h5` с фильтром `stop_frac ≥ 0.9`) →
     параллельно `...-23` (график из `csv/bleu-results.csv`), `...-24`, `...-31`.
     Ядра связаны через `kernel_sources`; демо-картинки 24/31 вытягиваются из рендеров
     исторического 24 по raw.githubusercontent (аналог `scripts/restore_downloads_images.py`).
     Локальный резерв (Metal): `14 → 21 → 22 → 24 → 31` тем же кодом — setup-ячейки
     на Kaggle являются no-op'ом локально, resume-гарды те же.
   - 01 (dogs): `01-creating-model.ipynb` (densenet/vgg16/alexnet × 20 эпох; завершённость стадий отмечают
     `models/history-*.pkl` и файлы-флаги) → выбор лучшего бэкбона по `models/history-*.pkl`
     (или evaluate-значениям) и `cp models/dog-breed-classifier-<лучший>.h5
     models/dog-breed-classifier.h5` → `02-using-model.ipynb`.
   - 02 (springfield): локально `01-springfield-classifier.ipynb` на MPS (часы; поэпеховый
     resume в `models/sf-resume-*`), либо облачный прогон по образцу
     `02-springfield-classifier/kaggle-run6/sf-kaggle-source.ipynb`
     (`kaggle kernels push`, GPU; артефакты — `kaggle kernels output`).
   - 04: `01-stock-forecasting.ipynb` (нужен bitcoin-csv; минуты).
   - 05: `method-catboost.ipynb`, `method-knn.ipynb` — CPU-исключения политики; `method-knn`
     требует `data/forest_dataset.csv` (первые 10000 строк Covertype с числовой шапкой).
7. **Ориентиры результатов перепрогонов 2026-12:** dog densenet val_acc 0.8597; vgg16 0.7992;
   alexnet 0.0952 (авторский patience=5); springfield 0.9861 (Kaggle) / submission (4432,2);
   caption (Kaggle run1) лучший BLEU-1 0.5601 (vgg16-2/model-6), 0.4790 (inception-2/model-9).

Всё, что здесь не перечислено, в число воспроизводимых шагов не входит: ноутбуки 11–13 —
историческая документация подготовки данных (`23-plot-evaluations.ipynb` с перепрогона 25.12
строит кривые из отслеживаемого `csv/bleu-results.csv`, а не из хардкода 2021).


## Быстрый старт

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# GPU-стек TF (обязателен, см. «Политика GPU» ниже):
uv pip install tensorflow==2.15.1 tensorflow-metal==1.2.0
./scripts/smoke.sh
```

Ноутбуки открываются из Jupyter; автономные (05/06) прогоняются и headless — на GPU-ядре:
`jupyter nbconvert --to notebook --inplace --execute --ExecutePreprocessor.kernel_name=dl2021gpu 06-nets/mnist-comparison.ipynb`.

## Политика GPU (с 24.12.2026)

Любое обучение нейросетей выполняется **только на GPU Apple Silicon**: TensorFlow — через
`tensorflow-metal` (стек заморожен на TF 2.15.1 + metal 1.2.0 — более новых релизов плагина
нет, `tf-mlx-plugin` недоступен), PyTorch — через MPS. Обучение на CPU запрещено.

* Воспроизводимость окружения: `requirements-gpu-lock.txt` (снимок `uv pip freeze` GPU-стека).
* Ядро: `python -m ipykernel install --user --name dl2021gpu`.
* Приёмка окружения перед тяжёлыми прогонами — `scripts/gpu_gauntlet.py` (стадии G2–G7:
  conv+BN, imagenet-бэкенды, реальный fine-tune, LSTM-генератор, round-trip чекпоинтов,
  конкурентность). Все стадии должны дать PASS.
* **Исключения (non-neural baselines, утверждены):** `method-catboost` (CatBoost GPU = только
  CUDA) и `method-knn` (sklearn, GPU-хода нет) — остаются CPU-вычислениями классических
  методов; это не нейросетевое обучение и в политику не входит.
* Провенанс артефактов: `01` (densenet/vgg16), `21–24` и `31` (caption), `04-stock`,
  `net-elastic` получены **до** смены политики (CPU, 23–24.12.2026) и помечены здесь;
  `alexnet`-стадия `01`, `02-using-model` и `02-springfield` перепрогнаны на GPU
  (Metal / MPS) с гардами перезапуска (checkpoint+history/phase-флаги).
  Фронт `02-springfield` финально перепрогнан на **Kaggle GPU** (сессия
  `dl2021-springfield-gpu-run6`, 24.12.2026): 21 эпоха fine-tuning, val_acc 0.9861;
  артефакты: веса `*.pth` —
  в Release `gpu-2026-12`; `my_springfield_submission.csv` и консольный лог
  `kaggle-run6/run6-console.log` — в репозитории и рабочем клоне. Экспорт
  исполненного HTML Kaggle падал на `KeyError('state')` — корневая причина: мёртвый
  colab-блок `metadata.widgets` без ключа `state` в исходном ноутбуке 2021. Удалён;
  исполненная версия run6 интегрирована в `01-springfield-classifier.ipynb`
  (16 output-ячеек: сплит 24827/4432, 5+20 эпох, финальная `val_acc 0.9861`, plots),
  полная копия — `kaggle-run6/dl2021-springfield-gpu-run6-executed.ipynb`.
* GPU-тайминги (M5, 16 ГБ): fine-tune densenet: 60 шагов ≈ 25 с (CPU ≈ 27 мин/эпоху, ~×60);
  02-using-model — 4 мин; очереди с гардами больше не теряют прогресс при падении процесса.

## Лицензия

Код и ноутбуки — [Apache License 2.0](LICENSE), Copyright 2021 Andrey Kuznetsov.
Весь материал репозитория, включая PDF-отчёты, распространяется под Apache-2.0.
