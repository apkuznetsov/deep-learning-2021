#!/usr/bin/env bash
# Смоук-проверка окружения deep-learning-2021 (см. README, «Быстрый старт»).
# Выход 0 — окружение пригодно. ПОЛИТИКА: обучение только на GPU Apple Silicon —
# отсутствие TF-GPU (tensorflow-metal) или MPS фатально.
set -uo pipefail
py="${PYTHON:-python3}"
rc=0

echo "== Python: $($py -V)"

"$py" - <<'PY' || rc=1
import sys
try:
    import tensorflow as tf
    print(f"TensorFlow {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print("TF GPU:", [g.name for g in gpus], "(tensorflow-metal активен)")
    else:
        print("TF GPU: НЕТ — политика GPU нарушена (нужен tensorflow-metal==1.2.0 при TF 2.15.1)")
        sys.exit(1)
except Exception as e:
    print("TF: FAIL —", e); sys.exit(1)
PY

"$py" - <<'PY' || rc=1
import sys
try:
    import torch, torchvision
    mps = torch.backends.mps.is_available()
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, MPS: {'да' if mps else 'нет (CPU)'}")
    if not mps:
        print("МПС: НЕТ — политика GPU нарушена"); sys.exit(1)
except Exception as e:
    print("torch: FAIL —", e); sys.exit(1)
PY

"$py" - <<'PY' || rc=1
# Критическая точка миграции: трекуемый tokenizer.pkl создан объектом
# keras_preprocessing.text.Tokenizer; проверяем, что tf.keras его читает.
import pickle, sys
try:
    import tensorflow as tf
    tk = pickle.load(open('03-image-caption-generator/tokenizer.pkl','rb'))
    print("tokenizer.pkl: unpickle ОК, класс =", type(tk), "словарь =", len(tk.word_index))
except Exception as e:
    print("tokenizer.pkl: FAIL —", e)
    print("=> См. вопрос Р3 (REFACTORING_PLAN.md): пересоздать pkl через tf.keras.Tokenizer")
    print("   или оставить пакет keras-preprocessing в requirements.")
    sys.exit(1)
PY

"$py" - <<'PY' || rc=1
import sys
try:
    import ipykernel  # noqa: F401
except Exception as e:
    print("ipykernel: FAIL —", e); sys.exit(1)
print("ipykernel: установлен")
PY

if command -v jupyter >/dev/null 2>&1; then
    jupyter kernelspec remove -f dl2021 >/dev/null 2>&1 || true
    jupyter kernelspec remove -f dl2021gpu >/dev/null 2>&1 || true
    "$py" -m ipykernel install --user --name dl2021gpu --display-name "dl2021gpu" >/dev/null \
        && echo "ядро Jupyter 'dl2021gpu': зарегистрировано" || { echo "ядро: FAIL"; rc=1; }
else
    echo "jupyter: НЕ НАЙДЕН (нужен для nbconvert --execute)"; rc=1
fi

# grep-запрет CPU-привязок в ноутбуках (политика GPU)
if grep -rlE "tf\\.device\\('/cpu:0'\\)|device *= *[\"']cpu[\"']" --include="*.ipynb" 01-dog-breed-classifier 02-springfield-classifier 03-image-caption-generator 04-stock-forecasting 05-methods 06-nets 2>/dev/null; then
    echo "CPU-привязки найдены — нарушена политика GPU"; rc=1
fi

echo "== smoke: $([ $rc -eq 0 ] && echo OK || echo ПРОБЛЕМЫ — см. выше)"
exit $rc
