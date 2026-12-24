#!/usr/bin/env python3
"""Сверка классов датасета Симпсонов с label-encoder.pkl из 02-springfield-classifier.

Использование:
    python scripts/check_springfield_coverage.py [ПАПКА_С_ДАТАСЕТОМ]

Папка — корень, внутри которого лежат подпапки-персонажи (например,
data/simpsons-faces/ после распаковки архива kostastokis/simpsons-faces).
Выход: покрывает ли датасет все 42 класса из эталонного энкодера.
"""
import pickle
import sys
from pathlib import Path

import pandas as pd  # для загрузки label-encoder.pkl

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "02-springfield-classifier" / "label-encoder.pkl"


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data"
    # найти директорию с максимальным числом подпапок-персонажей
    candidates = [d for d in root.rglob("*") if d.is_dir()]
    dirs = [d for d in candidates if any(x.is_dir() for x in d.iterdir())]
    if not dirs:
        print(f"в {root} не найдено папок с датасетом; скачайте архив (см. README)")
        return 2
    base = max(dirs, key=lambda d: sum(1 for x in d.iterdir() if x.is_dir()))
    got = {p.name for p in base.iterdir() if p.is_dir()}

    le = pickle.load(open(ENC, "rb"))
    want = set(le.classes_)
    missing = sorted(want - got)
    extra = sorted(got - want)
    print(f"каталог датасета: {base}")
    print(f"классов в энкодере: {len(want)}, в датасете: {len(got)}")
    print(f"ПОКРЫТИЕ: {len(want) - len(missing)}/{len(want)}")
    if missing:
        print("НЕ хватает:", ", ".join(missing))
    if extra:
        print("лишние папки (игнорируются при маппинге):", ", ".join(extra[:10]) + (" …" if len(extra) > 10 else ""))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
