#!/usr/bin/env bash
# Догрузка датасетов с Kaggle через CLI (токен ~/.kaggle/kaggle.json читает сам CLI —
# скрипт его не открывает и не печатает).
#
# Требования: pip install kaggle; ~/.kaggle/kaggle.json (Kaggle → Settings → API → Create New Token).
#
# Скачивает в data/ репозитория:
#   1) jessicali9530/stanford-dogs-dataset — оригинальные images.tar.gz + annotations.tar.gz
#   2) kostastokis/simpsons-faces — 42 персонажа для 02-springfield-classifier
# После — раскладка Stanford Dogs (Images/<breed>/<synset>_N.jpg) приводится к структуре
# stanford-dogs-dataset/images/Images и annotations/Annotation; проверка покрытия Симпсонов —
# отдельным чекером.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data
mkdir -p "$DATA"

if [[ ! -f "$HOME/.kaggle/kaggle.json" && ! -f "$HOME/.kaggle/access_token" ]]; then
    echo "нет учётных данных Kaggle (~/.kaggle/kaggle.json ИЛИ ~/.kaggle/access_token) — см. шапку скрипта" >&2
    exit 1
fi

echo "== Stanford Dogs (images + annotations)"
kaggle datasets download -d jessicali9530/stanford-dogs-dataset -p "$DATA/raw-stanford-dogs" --unzip

echo "== Simpsons faces (42)"
kaggle datasets download -d kostastokis/simpsons-faces -p "$DATA/raw-simpsons" --unzip

echo "готово: содержимое в $DATA/raw-stanford-dogs и $DATA/raw-simpsons"
echo "раскладку Stanford Dogs для ноутбука 01 собирает: python scripts/assemble_stanford_dogs.py"
