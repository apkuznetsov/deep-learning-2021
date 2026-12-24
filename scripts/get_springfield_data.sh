#!/usr/bin/env bash
# Скачивание датасета Симпсонов (42 класса) для 02-springfield-classifier.
# Нужен Kaggle-токен: ~/.kaggle/kaggle.json (https://www.kaggle.com/settings/api).
# Канонический источник: https://www.kaggle.com/datasets/kostastokis/simpsons-faces
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v kaggle >/dev/null 2>&1; then
    echo "kaggle CLI не найден. Установите: pip install kaggle" >&2
    exit 1
fi
if [[ ! -f "$HOME/.kaggle/kaggle.json" ]]; then
    echo "нет токена ~/.kaggle/kaggle.json — возьмите его на https://www.kaggle.com/settings/api" >&2
    exit 1
fi

mkdir -p data
kaggle datasets download -d kostastokis/simpsons-faces -p data --unzip
python scripts/check_springfield_coverage.py data
echo "готово:Train/TEST пути для ноутбука 02 — data/springfield/{train,test} (см. конфиг-ячейку)"
