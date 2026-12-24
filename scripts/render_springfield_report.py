#!/usr/bin/env python3
"""Генерация about.pdf для 02-springfield-classifier из артефактов перепрогона.

Страницы: (1) метрики и конфигурация, (2) кривые потерь fine-tune (Epoch-строки
исполненного ноутбука run6), (3) сетка предсказаний (embedded PNG из того же
ноутбука). Источник — только отслеживаемые в git файлы.

Запуск:  python scripts/render_springfield_report.py   (пишет about-ru.pdf)
"""
import base64
import io
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

SRC = Path(__file__).resolve().parent.parent / "02-springfield-classifier"
NBP = SRC / "01-springfield-classifier.ipynb"

nb = json.load(open(NBP))
rec, split_note = [], None
demos = []
for c in nb["cells"]:
    for o in c.get("outputs", []):
        b = o.get("data", {}).get("image/png")
        if b:
            demos.append(Image.open(io.BytesIO(base64.b64decode(b))))
    t = "".join("".join(o.get("text", "")) for o in c.get("outputs", []) if o.get("output_type") == "stream")
    if "kaggle split" in t:
        split_note = [l for l in t.splitlines() if "kaggle split" in l][0].strip()
    for l in t.splitlines():
        m = re.match(r"Epoch (\d+) train_loss: ([0-9.]+)\s+val_loss ([0-9.]+) train_acc ([0-9.]+) val_acc ([0-9.]+)", l.strip())
        if m:
            rec.append(tuple(float(x) for x in m.groups()))

with PdfPages(SRC / "about-ru.pdf") as pdf:
    # 1) титул
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.08, .92, "Классификация персонажей Спрингфилда", fontsize=20, weight="bold")
    fig.text(.08, .885, "Отчёт по чистому перепрогону 2026-12 (Kaggle GPU, сессия dl2021-springfield-gpu-run6)", fontsize=11)
    body = [
        "Задача: 42 персонажа (The Simpsons), EfficientNet-b2, два этапа обучения.",
        "",
        "Конфигурация:",
        "  • данные: jfgm2018/the-simpsons-dataset-compilation-49-characters,",
        f"  • {split_note or 'сплит: 24827 train / 4432 test'}; val — 20% от train (stratified),",
        "  • этапы: feature extraction 5 эпох (b=128, только fc), fine-tuning 20 эпох (b=64, все слои),",
        "  • AdamW, StepLR(3, 0.5), CrossEntropyLoss; seed 42; early stop patience=5 (не сработал),",
        "  • устройство: cuda (Kaggle P100); выбор кодом mps→cpu для локальных прогонов,",
        "  • поэджейковые resume-снапшоты models/sf-resume-* (+фазовые флаги).",
        "",
        "Результаты:",
        f"  • финальная val_acc: {rec[-1][4]:.4f} (эпоха {rec[-1][0]:.0f})" if rec else "  • (нет Epoch-строк)",
        "  • f1 (weighted, 20 сэмплов val): 1.0",
        "  • предсказания для курса: my_springfield_submission.csv (4432 строки)",
        "  • веса: efficientnet-weights-for-springfield-classification.pth (30 МБ, GitHub Release gpu-2026-12)",
        "",
        "Метрика времени: feature extraction 44 мин, fine-tune 140 мин (P100).",
        "История вопроса: baseline автора 2021 — тот же пайплайн (см. reproduction-ru.md, секция 02);",
        "перепрогон 2026 подтверждает воспроизводимость на современном стеке (torch 2.2.2).",
    ]
    fig.text(.08, .80, "\n".join(body), fontsize=11, va="top", family="DejaVu Sans")
    pdf.savefig(fig); plt.close(fig)

    # 2) кривые
    if rec:
        fig, ax = plt.subplots(figsize=(8.27, 5))
        e = [r[0] for r in rec]
        ax.plot(e, [r[1] for r in rec], "-o", ms=4, label="train loss")
        ax.plot(e, [r[2] for r in rec], "-s", ms=4, label="val loss")
        ax2 = ax.twinx()
        ax2.plot(e, [r[4] for r in rec], "-^", ms=4, color="green", label="val acc")
        ax2.set_ylim(0.9, 1.0); ax2.set_ylabel("val acc", color="green")
        ax.set_xlabel("epoch"); ax.set_title("Fine-tuning (20 epochs, Kaggle P100)")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center left")
        ax.grid(alpha=.3)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # 3) демо-сетка
    if demos:
        big = demos[-1]
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle("Примеры предсказаний (val-выборка, run6 outputs)", fontsize=13)
        plt.imshow(big); plt.axis("off")
        pdf.savefig(fig); plt.close(fig)

print("ok", SRC / "about.pdf", "| epochs:", len(rec), "| demos:", len(demos))
