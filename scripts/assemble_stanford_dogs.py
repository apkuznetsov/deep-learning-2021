#!/usr/bin/env python3
"""Ассемблер раскладки Stanford Dogs для 01-dog-breed-classifier.

Скрипт get_kaggle_data.sh качает jessicali9530/stanford-dogs-dataset в
data/raw-stanford-dogs (внутри — images.tar.gz и annotations.tar.gz). Ноутбук
01-creating-model ожидает другую раскладку:

    data/stanford-dogs-dataset/images/Images/<порода>/<id>.jpg
    data/stanford-dogs-dataset/annotations/Annotation/<порода>/<id>   (XML без расширения)

Этот скрипт распаковывает тарболы и собирает нужную структуру жёсткими ссылками
(файлы изображений в архиве лежат плоско: images/<id>.jpg). Идемпотентен:
повторный запуск дополняет/пересобирает без удаления готового cropped/.

Запуск:  python scripts/assemble_stanford_dogs.py [ПУТЬ_ДО_data]
Ожидаемо: 120 пород, 20580 изображений (выводит счётчики).
"""
import os
import shutil
import sys
import tarfile
from pathlib import Path

data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data"
raw_dir = data / "raw-stanford-dogs"
dst = data / "stanford-dogs-dataset"


def find_tarball(name_part):
    for base in (raw_dir, data):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.tar.gz")):
            if name_part in p.name:
                return p
        for p in sorted(base.rglob("*.tgz")):
            if name_part in p.name:
                return p
    return None


def ensure_extracted(tar_path, marker):
    """Распаковать в raw_dir, если уже не распаковано (маркер — верхняя папка архива)."""
    target = raw_dir / marker.split("/")[0]
    if target.exists():
        return target
    print(f"распаковка {tar_path.name} …")
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        tf.extractall(raw_dir, filter="data")
    return raw_dir / names[0].split("/")[0]


def main():
    if not dst.exists():
        (dst / "images").mkdir(parents=True)
    img_out = dst / "images" / "Images"
    ann_out = dst / "annotations" / "Annotation"
    img_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    # 1) flat-изображения
    flat_imgs = None
    cand = data / "images"
    if cand.is_dir():
        flat_imgs = cand
    else:
        tb = find_tarball("images")
        if tb is None:
            sys.exit("нет images.tar.gz (сначала bash scripts/get_kaggle_data.sh)")
        flat_imgs = ensure_extracted(tb, "images") / "images"
        if not flat_imgs.is_dir():
            flat_imgs = ensure_extracted(tb, "images")
    n_img = len(list(flat_imgs.glob("*.jpg")))
    print(f"плоские изображения: {n_img} в {flat_imgs}")

    # 2) аннотации (порода/id без расширения)
    tb = find_tarball("annotation")
    ann_root = None
    if tb is not None:
        top = ensure_extracted(tb, "annotations")
        for guess in (top / "annotations" / "Annotation", top / "Annotation", top):
            if (guess / next((p for p in guess.iterdir() if p.is_dir()), Path("x"))).exists():
                ann_root = guess if any(d.is_dir() for d in guess.iterdir()) else None
                if ann_root:
                    break
    if ann_root is None:
        sys.exit("нет annotations.tar.gz с папками пород")
    breeds = sorted(p for p in ann_root.iterdir() if p.is_dir())
    print(f"пород: {len(breeds)}")

    linked = skipped = 0
    for breed in breeds:
        (img_out / breed.name).mkdir(exist_ok=True)
        (ann_out / breed.name).mkdir(exist_ok=True)
        for ann in breed.iterdir():
            if not ann.is_file():
                continue
            stem = ann.stem if ann.suffix else ann.name  # в исходнике расширения нет
            src_jpg = flat_imgs / (stem + ".jpg")
            if not src_jpg.exists():
                skipped += 1
                continue
            link = img_out / breed.name / (stem + ".jpg")
            if not link.exists():
                try:
                    os.link(src_jpg, link)
                except OSError:
                    shutil.copy2(src_jpg, link)
                linked += 1
            acopy = ann_out / breed.name / stem
            if not acopy.exists():
                shutil.copy2(ann, acopy)
    print(f"готово: просочено {linked} изображений, пропущено аннотаций без jpg: {skipped}")
    print(f"проверка: breeds={len(list(img_out.iterdir()))}, "
          f"files={sum(1 for _ in img_out.rglob('*.jpg'))}")


if __name__ == "__main__":
    main()
