#!/usr/bin/env python3
"""Восстановление демо-картинок data/downloads/00..04.jpg для 24-check-models.

В 2021 владелец держал эти 5 изображений в папке D:/downloads руками; сами файлы
в репозиторий не ложились, но их рендеры сохранились в outputs исторической версии
03-image-caption-generator/24-check-models.ipynb (ячейки print_image, base64 PNG).
Скрипт берёт самый первый коммит, затронувший файл, и вынимает 5 вложенных PNG как
jpg (качество = рендер matplotlib, исходные байты утрачены — для качественной
проверки подписей этого достаточно; reproduce 24/31 воспроизводится).

Запуск:  python scripts/restore_downloads_images.py [РЕПО]
Ожидаемо: data/downloads/00.jpg … 04.jpg (5 файлов), печать размеров.
"""
import base64
import io
import subprocess
import sys
from pathlib import Path

from PIL import Image

repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
nb_rel = "03-image-caption-generator/24-check-models.ipynb"

first = subprocess.run(
    ["git", "log", "--format=%H", "--reverse", "--", nb_rel],
    cwd=repo, capture_output=True, text=True, check=True,
).stdout.split()
if not first:
    sys.exit("история %s не найдена" % nb_rel)

raw = subprocess.run(
    ["git", "show", "%s:%s" % (first[-1], nb_rel)],
    cwd=repo, capture_output=True, text=True, check=True,
).stdout

import json
nb = json.loads(raw)
out_dir = repo / "data" / "downloads"
out_dir.mkdir(parents=True, exist_ok=True)
n = 0
for cell in nb["cells"]:
    for o in cell.get("outputs", []):
        b64 = o.get("data", {}).get("image/png")
        if not b64:
            continue
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        dst = out_dir / ("%02d.jpg" % n)
        im.save(dst, quality=95)
        print(dst, im.size)
        n += 1
print("восстановлено:", n, "файлов в", out_dir)
sys.exit(0 if n == 5 else 1)
