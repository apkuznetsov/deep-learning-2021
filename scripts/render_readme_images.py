#!/usr/bin/env python3
"""Ререндер витринных изображений README из исполненных ноутбуков 2026-12.

Заменяет устаревшие скриншоты 2021 актуальными картинками, собранными из
артефактов чистого перепрогона (только отслеживаемые в git файлы-источники):

  01-dog-breed-classifier/about.png
      метрики трёх бэкбонов + кривые vgg16 (models/history-vgg16.pkl) +
      демо-предсказания из исполненного 02-using-model.ipynb
  02-springfield-classifier/about.png
      кривые loss (Epoch-строки из исполненного 01-springfield-classifier.ipynb)
      + встроенные PNG-демо (visualization grid) + метрики (0.9861 / f1 / 4432)
  03-image-caption-generator/images/readme-1..5.png
      data/downloads/00..04.jpg + подписи vgg16/inception из 31-use-models.ipynb

Примечание: history-кривых densenet нет — стадия ушла до resume-гардов (потеря
ядра в CPU-прогоне), для неё показываем evaluate-метрику (0.8597).

Запуск (в корне репозитория, venv с matplotlib):  python scripts/render_readme_images.py
"""
import base64
import re
import io
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path(__file__).resolve().parent.parent


def cells(nb_path):
    return json.load(open(nb_path))["cells"]


def streams(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", [])
                   if o.get("output_type") == "stream")


def png_outputs(nb_path):
    out = []
    for i, c in enumerate(cells(nb_path)):
        for o in c.get("outputs", []):
            b = o.get("data", {}).get("image/png")
            if b:
                out.append((i, Image.open(io.BytesIO(base64.b64decode(b)))))
    return out


# ---------------- 01 dogs ----------------
def render_dogs():
    src = REPO / "01-dog-breed-classifier"
    fig = plt.figure(figsize=(12.5, 8), dpi=110)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.32, wspace=0.28)
    fig.suptitle("Stanford Dogs · clean-room rerun 2026-12 · TF 2.15.1 + tensorflow-metal (GPU policy)",
                 fontsize=12)

    ax = fig.add_subplot(gs[0, :1])
    ax.axis("off")
    hist = {}
    hp = src / "models" / "history-vgg16.pkl"
    if hp.exists():
        hist = pickle.load(open(hp, "rb"))
    rows = [
        ("DenseNet121", "0.8597", "CPU (pre-policy)", "20 ep, model = dog-breed-classifier.h5"),
        ("VGG16",       "0.7992", "CPU (pre-policy)", "9 ep, early stop (patience=5)"),
        ("AlexNet",     "0.0952", "Metal GPU",        "~7 ep, author patience=5 kept"),
    ]
    ax.set_title("val_acc / device / notes", loc="left", fontsize=11)
    y = 0.86
    for name, acc, dev, note in rows:
        ax.text(0.02, y, f"{name}", fontsize=11, weight="bold")
        ax.text(0.42, y, f"val_acc {acc}", fontsize=11)
        ax.text(0.74, y, dev, fontsize=9)
        ax.text(0.02, y - 0.085, note, fontsize=8.5, color="#555")
        y -= 0.24
    ax.text(0.02, 0.02, "history curves lost for pre-policy stages;\nvgg16 below — from models/history-vgg16.pkl",
            fontsize=8, color="#888")

    ax2 = fig.add_subplot(gs[0, 1:])
    if hist.get("val_acc"):
        ep = range(1, len(hist["val_acc"]) + 1)
        ax2.plot(ep, hist["acc"], "-o", ms=3, label="train acc")
        ax2.plot(ep, hist["val_acc"], "-s", ms=3, label="val acc")
        ax2.set_ylim(0, 1)
        ax2.legend(fontsize=9)
        ax2.set_title("VGG16 (121 breeds, fine-tune) — accuracy", fontsize=11)
        ax2.grid(alpha=.3)

    # демо из исполненного 02-using-model: png + top-5 текст
    demo = png_outputs(src / "02-using-model.ipynb")
    texts = [s.strip().splitlines() for s in (streams(c) for c in cells(src / "02-using-model.ipynb"))
             if "%" in s and "breed" not in s.lower()]
    n = min(3, len(demo))
    for j in range(n):
        axi = fig.add_subplot(gs[1, j])
        axi.imshow(demo[j][1])
        axi.axis("off")
        top = [l for l in (texts[j] if j < len(texts) else []) if "%" in l][:3]
        axi.set_title("\n".join(t.strip() for t in top), fontsize=7.5)
    if n == 0:
        fig.text(0.4, 0.25, "(demo outputs not found in executed 02-using-model.ipynb)", color="#a00")

    fig.savefig(src / "about.png", bbox_inches="tight")
    plt.close(fig)
    print("ok 01-dog-breed-classifier/about.png")


# ---------------- 02 springfield ----------------
def render_springfield():
    src = REPO / "02-springfield-classifier"
    nbp = src / "01-springfield-classifier.ipynb"
    fig = plt.figure(figsize=(12.5, 8), dpi=110)
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    fig.suptitle("The Simpsons (42 characters) · rerun on Kaggle GPU P100 · val_acc 0.9861 · f1(subsample) 1.0 · submission (4432, 2)",
                 fontsize=12)

    ax0 = fig.add_subplot(gs[:, :1]); ax0.axis("off")
    lines, finetune = [], False
    for c in cells(nbp):
        t = streams(c)
        for l in t.splitlines():
            if l.startswith("Epoch "):
                lines.append(l)
    import re
    rec = []
    for l in lines:
        m = re.match(r"Epoch (\d+) train_loss: ([0-9.]+)\s+val_loss ([0-9.]+) train_acc ([0-9.]+) val_acc ([0-9.]+)", l.strip())
        if m:
            rec.append(tuple(float(x) for x in m.groups()))
    ax0.set_title("final epochs (fine-tune)", loc="left", fontsize=11)
    tail = rec[-6:] if rec else []
    ax0.text(0.0, 0.9, "\n".join(f"{e:>3.0f}  tl {tl:.4f}  vl {vl:.4f}  acc {va:.4f}".replace(chr(9), " ") for e, tl, vl, ta, va in tail),
             fontsize=10, family="monospace")
    ax0.text(0.0, 0.25, "split: 24827 / 4432 (42 classes)\nstack: torch 2.2 MPS→cuda pick\nguards: models/sf-resume-*",
             fontsize=9, color="#555")

    if tail:
        ax1 = fig.add_subplot(gs[0, 1:])
        e = [r[0] for r in rec]
        ax1.plot(e, [r[1] for r in rec], "-o", ms=3, label="train loss")
        ax1.plot(e, [r[2] for r in rec], "-s", ms=3, label="val loss")
        ax1.set_title("loss curves (fine-tune, parsed from executed notebook)", fontsize=10)
        ax1.legend(fontsize=8); ax1.grid(alpha=.3)

    demos = png_outputs(nbp)
    big = [p for p in demos if p[1].size[0] > 500]
    if big and len(rec):
        ax2 = fig.add_subplot(gs[1, 1:])
        ax2.imshow(big[-1][1]); ax2.axis("off")
        ax2.set_title("prediction grid (from run6 outputs)", fontsize=10)

    fig.savefig(src / "about.png", bbox_inches="tight")
    plt.close(fig)
    print("ok 02-springfield-classifier/about.png, epoch rows:", len(rec))


# ---------------- 03 captions ----------------
def render_captions():
    src = REPO / "03-image-caption-generator"
    nbp = src / "31-use-models.ipynb"
    pngs = png_outputs(nbp)
    # pair captions with the exact demo files: take the two printed lines from each
    # captions_from_file(...downloads/NN.jpg...) cell (previously the first >=2-line
    # cell leaked the URL demo caption onto 00.jpg — off-by-one)
    cap_pairs = []
    for c in cells(nbp):
        csrc = "".join(c.get("source", [])) if c["cell_type"] == "code" else ""
        m = re.search(r"downloads/(\d\d)\.jpg", csrc)
        if not m:
            continue
        t = [l.strip() for l in streams(c).splitlines() if l.strip() and "tensorflow" not in l and "IPKernel" not in l]
        t = [l for l in t if "startseq" not in l]
        if len(t) >= 2:
            cap_pairs.append((int(m.group(1)), t[:2]))
    cap_pairs = [p for _, p in sorted(cap_pairs)]
    imdir = REPO / "data" / "downloads"
    made = 0
    for k in range(5):
        img_path = imdir / f"{k:02d}.jpg"
        if not img_path.exists() or k >= len(pngs):
            print("skip", k, "missing source")
            continue
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        scale = 640 / max(w, h)
        im = im.resize((int(w * scale), int(h * scale)))
        caps = cap_pairs[k] if k < len(cap_pairs) else ["", ""]
        fig, ax = plt.subplots(figsize=(im.size[0] / 100, im.size[1] / 100 + 0.9), dpi=110)
        ax.imshow(im); ax.axis("off")
        ax.set_title(f"VGG16: {caps[0]}\nInception: {caps[1]}", fontsize=9, loc="left")
        fig.savefig(src / "images" / f"readme-{k+1}.png", bbox_inches="tight")
        plt.close(fig)
        made += 1
    print(f"ok 03 images: {made}/5")


if __name__ == "__main__":
    render_dogs()
    render_springfield()
    render_captions()
    print("done")
