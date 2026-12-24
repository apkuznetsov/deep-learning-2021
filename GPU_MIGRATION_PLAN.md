# План миграции: все обучения — только на GPU Apple Silicon (M5) — v2 (после ревью)

Дата: 2026-12-24. Статус: **на согласовании у пользователя**. CPU-обучения запрещены политикой.
v2 учитывает адверсариальное ревью: исправлены семантика гарда dog, ложная «jetsam-гипотеза»,
серIALIZация, судьба имён h5/BLEU, resume для SF, механика установки metal и lock-файл.

## 0. Снимок: что остановлено (08:56) и что на диске

- dog6: alexnet убит на ~эпохе 5-6/20. **Опасность:** на диске частичный
  `models/dog-breed-classifier-alexnet.h5` БЕЗ `history-alexnet.pkl`, а текущий `stage_guard`
  проверяет только наличие h5 → при рестарте alexnet был бы **молча пропущен** (блокатор ревью).
  **Решение (делаем до любых прогонов):** правка гарда — пропуск стадии только при наличии
  `history-<arch>.pkl` (маркер завершённости); частичный alexnet-h5 удалить.
- SF9 (torch/MPS, 5ч44м) — убит, `torch.save` в ноуте один в конце → артефактов нет, всё вLoss.
- Все секвенсоры/мониторы убиты; nbconvert/ipykernel процессов нет.
- Готово и закоммичено (CPU-стек): caption 21/22/24/31, densenet(h5+val .8597)+vgg16(h5+history,
  early stop 9 эпох, .799), 04-stock, mnist-comparison (фактически уже MPS), knn/catboost/14/23.

## 1. Факты, определившие план (проверено сегодня)

1. Pypi: `tensorflow-metal` заморожен на **1.2.0** (поддерживает TF≤2.15); `tf-mlx-plugin` в
   индексе нет; ANE для обучения закрыт. → canonical GPU-стек TF = **TF 2.15.1 + metal 1.2.0**.
2. В `/tmp/dl2021-venv` (py3.10) этот стек установлен: `import tensorflow` сам обнаруживает
   `site-packages/tensorflow-plugins/libmetal_plugin.dylib` (без env-флагов/pth/импортов) и
   даёт `GPU:0`; мини-fit Dense+Adam на `/device:GPU:0` — **exit 0** (G1 пройден дважды, мной
   и ревьюером независимо).
3. В `/tmp/dl2021-cpu` metal-пакета нет вообще — поэтому там только CPU (объяснение «план Б»).
4. Краш-репорты 12:10/12:12 (P21-C/D в GPU-venv): **SIGABRT из libmetal_plugin**
   (`Abort trap: 6`), НЕ сегфолт и не jetsam-SIGKILL. Микро-fit не воспроизводит → триггер
   связан с реальной нагрузкой (генераторы/память/параллельные процессы). Гипотеза
   «упор в 16ГБ» **не подтверждена** — поэтому ниже: строгая сериализация + целевой gauntlet,
   а не догадки.
5. API ноутбуков (fit_generator, to_categorical, pad_sequences, ModelCheckpoint
   monitor="val_acc", metrics=["acc"]) совместим с TF 2.15.1 **без портирования** (тот же
   пакет, что в CPU-venv).
6. protobuf в venv'ах разный (cpu 7.3x, gpu 4.25.9): в GPU-прогонах «MessageFactory»-шум в
   outputs исчезнет — косметический дрейф артефактов фиксируем в README.

## 2. Окружение

- GPU-венв: `/tmp/dl2021-venv`; kernelspec — **переиспользовать существующий `dl2021`** если
  он указывает на этот venv (проверить `jupyter kernelspec list`), иначе зарегистрировать
  `dl2021gpu`; дубли удаляем (один venv = одно имя).
- Команда воспроизводimości с нуля (для README):
  `uv venv --python 3.10 /tmp/dl2021-venv && uv pip install --python /tmp/dl2021-venv/bin/python -r requirements.txt tensorflow==2.15.1 tensorflow-metal==1.2.0`
- **Lock:** `uv pip freeze > requirements-gpu-lock.txt` в репозиторий (первым коммитом миграции).
- requirements.txt: зафиксировать версии стека (см. §1.1), комментарий про metal меняем на
  «GPU-путь: TF 2.15.1 + metal 1.2.0; CPU-режим запрещён политикой».
- Запрет в коде: `grep -E "/cpu:0|device *= *[\"']cpu" notebooks` — gate в smoke.sh (hard-fail,
  а не print) + до правка: **dog cell15 `log_device_placement=True` → False** (флуд логов на
  metal; единственный device-хак во всех 18 ноутах — проверено).

## 3. Инвентарь «кто учится» (для политики, верифицирован grep'ом)

| Ноут | Фреймворк обучения | Путь GPU | Статус |
|---|---|---|---|
| 01-dog 01 | TF (3 fit) | metal | перепрогон по §6 |
| 01-dog 02 | infer | — | не обучение |
| 02-springfield | torch | **MPS ✓ работает** | +resume (§4) |
| 21-build | TF (2 fit) | metal | перепрогон |
| 04-stock | TF | metal | перепрогон (B) |
| 06/mnist-comparison | torch | MPS (уже device='mps' в коде) | уже GPU |
| 06/net-elastic | TF | metal | перепрогон (B) |
| 05/method-fully-connected-emulation | torch, **без device** | правка: `torch.device('mps')` + .to() | перепрогон (B) |
| 05/method-catboost | CatBoost | **GPU-хода на Apple Silicon нет** (только CUDA) | исключение (§7) |
| 05/method-knn | sklearn | GPU-хода нет | исключение (§7) |
| 11/12/13/14/23/batch-norm | не обучают | — | вне политики |
| 22/24/31 | eval/infer (TF) | metal, но это не fit | перепрогон в B ради консистентности |

## 4. ГАУНТЛЕТИ (обязателен перед тяжёлыми прогонами; скрипт `scripts/gpu_gauntlet.sh`)

G1 ✅ Dense+Adam на GPU — exit 0 (пройден дважды).
G2 Conv2D+BatchNorm+Adam, 20 эпох малой сетки — exit 0.
G3 imagenet-бэкенды (VGG16/InceptionV3/DenseNet121): load + forward batch16 (веса в ~/.keras
   уже скачаны → минуты).
G4 Реальная форма-1: fine-tune densenet121 (top-6 trainable), batch16, 200 шагов из дога с
   Sequence-генератором. Критерий: exit 0; baseline CPU: **dog vgg16 ≈ 24-25 мин/эпоха при
   3 конкурентах (densenet ≈ 27 мин)** — GPU-эпоха ≤ CPU-эквивалента; swap-прирост ≤ 0.5ГБ.
G4b Реальная форма-2: caption-RNN (Embedding+LSTM+TimeDistributed) fit_generator 500×20;
   критерий exit 0 **и** скорость ≥ CPU-baseline (LSTM на metal частично исполняется CPU-ops
   внутри плагина — это допустимо: устройство не выбирается вручную; но если стабильно медленнее
   CPU — эскалация, т.к. это подрывает смысл политики).
G5 h5 round-trip: загрузка CPU-натренированных `densenet121/vgg16` h5 + `history-*.pkl` в
   GPU-venv и продолжение (для варианта A).
G6 Конкурентность: G4b-подобная тренировка + одновременный eval 22-стиля на GPU — **до** PASS
   этого теста ничего рядом с тренировкой не запускаем (строго одна GPU-задача; снимает
   блокатор ревью №2).

## 5. Дисциплина 16 ГБ unified

- **Сериализация: ровно одна GPU-задача в каждый момент времени** (тренировка, eval, SF —
  общая очередь). Соседство разрешается только после PASS G6.
- Перед каждой стадией: wait `memory_pressure free ≥ 30%`; снап swap; рост swap > 1ГБ → резать
  batch (32→16→8, документируя в коммите).
- OMP_NUM_THREADS=4. Никаких `tf.device('/cpu:0')`/`device='cpu'` (gate §2).
- Учимся на инцидентах: seq-скрипты с ревизиями (seq18, seq19…), перед стартом — аудит
  `ps | grep seq` (зомби-секвенсор уже дважды плодил параллельные прогоны).

## 6. Варианты объёма перепрогона (решает пользователь)

**A. Инкремент:** GPU-очерёдью только незакрытое: (0) фикс гарда+удаление частичного alexnet →
(1) dog alexnet на GPU (~1-2ч) → (2) пересчёт лучшего бэкбона по history →
`cp models/dog-breed-classifier-<best>.h5 models/dog-breed-classifier.h5` (0.8597 densenet, если
alexnet не перебьёт) → (3) 02-using-model на GPU → (4) SF9 с resume-гардом (~4-6ч).
Итого ~6-9ч. CPU-артефакты помечаются в README «до_policy».

**B. Строгий (рекомендую при «CPU запрещено» без оговорок):** вся линия заново на GPU, один
секвенсор: `21 → 22 → (пересчёт best → rename bleu-*.h5 → фикс имён в 31) → 31 → 24 →
dog01 (3 стадии) → dog-final-h5 → 02 → SF → 04-stock → net-elastic → fc-emulation(+mps)`.
Оценки GPU: dog densenet 1-2ч, vgg16 1-2ч, alexnet ~1ч; caption 21 с GPU-extraction ~1ч
(note: время выкачки на 40% — per-image python/predict overhead, ускорение ×2-4, не ×10);
22 батчинг — ~15 мин; SF 3-5ч (MPS); stock/elastic/fc — <1ч суммарно. **Итого 10-15ч** →
финиш к утру/дню. Все BLEU/accuracy пересчитываются — артефакты перезапуска независимы,
сверяем порядок величин с авторскими (~0.5 BLEU-1), не байты.
Шаг про 23: его массивы BLEU — хардкод авторских 2021-чисел; **не переписываем**, помечаем в
README «23 = авторские числа для сверки шкалы» (иначе фальсификация «истории»).

## 7. Классический ML вне нейросетей (нужно явное решение)

CatBoost (GPU = только CUDA) и sklearn kNN (нет GPU) физически не могут на M5-GPU.
Предложение: **официальное исключение «non-neural baselines»** в README + в этом плане; их
ноутбуки (knn, catboost) не перепрогоняются. Если пользователь не принимает исключение —
эти два фронта остаются навсегда «как есть», без обновлений.

## 8. Изменения ноутбуков (список правок, каждая — коммит)

1. `01-dog`: stage_guard → «h5 И history,pkl ⇒ skip», иначе учить (фикс частичного alexnet);
   cell15 `log_device_placement=False`; (опц. batch ↓ по факту §5).
2. `21-build`: перенос dog-гарда (h5+history per family) — переживёт смерть ядра.
3. `02-springfield`: пер-эпохный `torch.save({'model':state,'opt':..,'history':..},
   models/sf-resume.pt)` + skip/resume-гард в начале train-секции (снимает риск повторной
   потери 6ч — блокатор-мейджор ревью №5).
4. `method-fully-connected-emulation`: `device = torch.device('mps' if ... else 'cpu')` +
   перенос тензоров/моделей (политика §2; обучение там секунды, но CPU-обучение).
5. `31-use-models`: имена `bleu-*.h5` — генерируются пересчётом после 22 (шаг секвенсора),
   не руками.

## 9. Пусковая механика

1. `scripts/gpu_gauntlet.sh` (G2→G6) — последовательно, лог `/tmp/gauntlet.log`, ~20-40 мин.
   Любой FAIL → стоп, отчёт, не стартуем очередь.
2. Очередь (секвенсор seq18, по выбранному A/B): шаги §6, каждый nbconvert = GPU-kernelspec,
   timeout 43200, пул-гард, аудит процессов; после каждого — cp ipynb в репо, аудит
   error-outputs (кроме осознанных шумов), коммит «GPU rerun: …».
3. smoke.sh: hard-fail без `GPU:0`; grep-запрет CPU-пинов (§2).
4. Финальный отчёт: таблица фронт→устройство→метрики→время, сравнение CPU/GPU (для README и
   истории).

## 10. Первые 30 минут после одобрения

1. фикс гарда dog + удаление частичного alexnet-h5 + log_device_placement=False;
2. kernelspec-аудит/регистрация; `uv pip freeze > requirements-gpu-lock.txt` + коммит;
3. запуск G2→G6; пауза и отчёт PASS/FAIL + тайминги;
4. старт очереди (A/B — как решит пользователь).

## 11. Открытые вопросы к пользователю

1. **A или B** (§6) — строгость перепрогона? (рекомендую B)
2. **Исключение catboost/sklearn** (§7) — принимаем «non-neural baselines» как исключение?
3. Готовность ждать B-очередь ~10-15ч (финиш к утру) против A ~6-9ч;
4. SF resume-патч (§8.3) — ок менять ноутбук (это отклонение от «авторского кода», но спасает
   6ч-прогоны).
