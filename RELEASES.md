# Фаза 6: GitHub Releases + очистка истории (ранбук)

**Статус: RELEASE ПУБЛИКОВАН 24.12.2026** —
[gpu-2026-12](https://github.com/apkuznetsov/deep-learning-2021/releases/tag/gpu-2026-12)
(7 ассетов, ~965 МБ, target `refactoring`). Пуш веток и PR — за владельцем (решение 24.12:
force-push не делать до явной команды). Остальной текст — исторический ранбук.

Ветка `refactoring` готова к пушу. Этот файл — пошаговый план для владельца репо
(PR/force-push делает владелец). Шаги не выполнялись агентом намеренно.

## 1. git filter-repo — вычистить большие артефакты из истории

Цель: удалить из всей истории `csv/*.pkl`-размерности >5МБ и исторические blobs
(R1: `ru-12k.csv` ~16МБ удалён из рабочего дерева, но остаётся в истории коммитов
2021). Требуется git-filter-repo (`brew install git-filter-repo`).

```bash
# ЧЕРНОВИК — клон, потом сверка, потом замена origin
git clone --mirror /Users/andrey/p/deep-learning-2021 /tmp/dl-repo-clean
cd /tmp/dl-repo-clean
git filter-repo --invert-paths \
  --path-glob '*.csv' --path-glob '*/tokenizer.pkl' \
  --strip-blobs-bigger-than 5M
# проверка: du -sh .git (цель < 30МБ), git log --oneline | wc -l без потерь коммитов
```

Внимание: `*/tokenizer.pkl` (1.1МБ) трекнется намеренно (белый список R3) — глоб
выше убрать, если он не нужен в истории. После сверки — заменить `origin` и
`git push --force --mirror` (или обычный force-push веток).

## 2. GitHub Releases — веса (gitignored, артефакты прогонов 23–24.12.2026)

Манифест (файлы в `/tmp/dl2021-clean/`, sha256 — префикс 16 hex):

Дополнительно: Kaggle-run6 вернул свой `label_encoder.pkl` (sklearn 1.7, байт-в-байт
отличается от трекнутого авторского `label-encoder.pkl` 1.0 при тех же 42 классах).
Он остаётся в clone для рантайма; в репо — только белый список с дефисом. При
желании добавить его в Release:
`/tmp/dl2021-clean/02-springfield-classifier/label_encoder.pkl`.

| Файл | Размер | sha256[0:16] | Источник прогона |
|---|---|---|---|
| dog-breed-classifier.h5 | 46.7MB | 4815ba4e5b5de50f | densenet (val 0.8597, CPU до-политики, финальный выбор) |
| dog-breed-classifier-densenet121.h5 | 46.7MB | 4815ba4e5b5de50f | —"— (тот же вес) |
| dog-breed-classifier-vgg16.h5 | 277.9MB | 553987c617b2d975 | CPU до-политики (val 0.7992, early stop 9) |
| dog-breed-classifier-alexnet.h5 | 252.9MB | 0805ec2ba0fd0201 | **Metal GPU** (val 0.0952 — авторский patience=5 ранний стоп) |
| efficientnet-weights-for-springfield-classification.pth | 30.0MB | fd7cb14227e16582 | **Kaggle GPU P100** (val_acc 0.9861, run6) |
| bleu-0568851-vgg16.h5 | 219.1MB | 8e6a5f5d3ae57c7b | caption, CPU до-политики (vgg16-2/model-14) |
| bleu-0477972-inception.h5 | 138.4MB | b5f4783c45713ae7 | caption, CPU до-политики (inception/model-2) |

```bash
gh release create gpu-2026-12 \
  /tmp/dl2021-clean/01-dog-breed-classifier/models/dog-breed-classifier.h5 \
  /tmp/dl2021-clean/01-dog-breed-classifier/models/dog-breed-classifier-vgg16.h5 \
  /tmp/dl2021-clean/01-dog-breed-classifier/models/dog-breed-classifier-alexnet.h5 \
  /tmp/dl2021-clean/02-springfield-classifier/efficientnet-weights-for-springfield-classification.pth \
  /tmp/dl2021-clean/03-image-caption-generator/models/bleu-0568851-vgg16.h5 \
  /tmp/dl2021-clean/03-image-caption-generator/models/bleu-0477972-inception.h5 \
  --target refactoring --title "Model weights (cleanroom reruns 2026-12, GPU policy)" \
  --notes-file <этот файл или краткие заметки>
```

Дубликат densenet в списке не нужен (02 читает `dog-breed-classifier.h5`).

## 3. Пуш и PR (делает владелец)

```bash
cd /Users/andrey/p/deep-learning-2021
git push -u origin refactoring          # обычный пуш ветки
# PR refactoring → main
```
Если история пересоздана filter-repo — пуш зеркала из шага 1 вместо этого.

## 4. Что уже готово в репо (кратко)

- `refactoring`: ~55 коммитов (рефакторинг O1–O12 + cleanroom-перепрогоны + GPU-политика).
- GPU-политика: README («Политика GPU»), `requirements-gpu-lock.txt`,
  `scripts/gpu_gauntlet.py` (G2–G7 ALL PASS), smoke.sh hard-fail, гарды resume во
  всех тяжёлых ноутах.
- Метрики перезапусков: dog densenet 0.8597 / vgg16 0.7992 / alexnet 0.0952;
  springfield Kaggle 0.9861; caption best BLEU-1 0.5689 (vgg16-2/model-14),
  inception 0.4780; stock MAE-живой; knn/catboost/mnist/batchnorm — закрыто.
