#!/usr/bin/env python3
"""GPU-политика: приёмочный гаунтлет M5/Metal перед тяжёлыми прогонами.

Стадии: G2 CNN+BN, G3 imagenet-бэкенды, G4 densenet fine-tune на реальных данных,
G5 caption-LSTM генератор, G6 round-trip CPU-чекпойнтов (resume для варианта A),
G7 конкурентность train+eval (до PASS — очередим строго последовательно).

Запуск (из venv окружения репозитория; G4 требует собранный data/stanford-dogs-dataset,
G6 — чекпойнты дог-фронта в DL2021_WORKDIR, без них стадии печатают skip):
    OMP_NUM_THREADS=4 DL2021_DATA=<путь к data/> python scripts/gpu_gauntlet.py
Выход:  0 — все стадии PASS; 1 — FAIL с указанием стадии.
"""
import os, subprocess, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
DATA = os.environ.get("DL2021_DATA", "/Users/andrey/p/deep-learning-2021/data")
CLEAN = "/tmp/dl2021-clean"

import numpy as np
import tensorflow as tf  # tensorflow-plugins/libmetal_plugin.dylib подхватывается сам
from tensorflow.keras import backend as K

def mem():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    free = next((l.strip() for l in out.splitlines() if "free percentage" in l), "?")
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    return f"{free} | {swap}"

def check_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("FATAL: GPU:0 not visible"); sys.exit(1)
    print("devices:", [d.name for d in tf.config.list_physical_devices()])
    return gpus

def g2_cnn_bn():
    from tensorflow.keras import layers, models
    x = np.random.rand(256, 64, 64, 3).astype("float32")
    y = np.random.randint(0, 4, 256)
    m = models.Sequential([
        layers.Input((64, 64, 3)),
        layers.Conv2D(16, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(32, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.GlobalMaxPooling2D(), layers.Dense(4, activation="softmax")])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["acc"])
    h = m.fit(x, y, epochs=20, verbose=0)
    assert h.history["loss"][-1] < h.history["loss"][0], "loss not decreasing"
    assert "acc" in h.history, "metrics=['acc'] must produce 'acc' key (monitor compat)"

def g3_backbones():
    from tensorflow.keras.applications import VGG16, InceptionV3, DenseNet121
    for cls in (VGG16, InceptionV3, DenseNet121):
        t = time.time()
        b = cls(weights="imagenet")
        img = np.random.rand(16, b.input_shape[1], b.input_shape[2], 3).astype("float32")
        out = b.predict(img, verbose=0)
        print(f"    {cls.__name__}: forward {out.shape} {time.time()-t:.1f}s")

def g4_densenet_finetune():
    from tensorflow.keras.applications import DenseNet121
    from tensorflow.keras import layers, Model
    from tensorflow.keras.utils import to_categorical
    gen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0/255, validation_split=0.1)
    it = gen.flow_from_directory(f"{DATA}/stanford-dogs-dataset/cropped", target_size=(224, 224),
                                 batch_size=16, class_mode="categorical", subset="training", shuffle=True)
    vit = gen.flow_from_directory(f"{DATA}/stanford-dogs-dataset/cropped", target_size=(224, 224),
                                  batch_size=16, class_mode="categorical", subset="validation", shuffle=False)
    base = DenseNet121(weights="imagenet", include_top=False)
    for l in base.layers[:-6]:
        l.trainable = False
    inp = layers.Input((224, 224, 3))
    x = base(inp)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation="relu")(x); x = layers.Dropout(.5)(x)
    x = layers.Dense(512, activation="relu")(x); x = layers.Dropout(.5)(x)
    out = layers.Dense(it.num_classes, activation="softmax")(x)
    m = Model(inp, out)
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["acc"])
    t = time.time()
    h = m.fit(it, steps_per_epoch=60, validation_data=vit, validation_steps=15, epochs=1, verbose=2)
    dt = time.time() - t
    print(f"    60+15 steps: {dt:.0f}s  val_acc={h.history['val_acc'][-1]:.3f}")
    assert "val_acc" in h.history, "monitor key check"
    return dt

def g5_caption_lstm():
    from tensorflow.keras import layers, models, Model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    V, W, D = 4000, 22, 64
    emb = np.random.rand(400, D).astype("float32")
    seq = np.random.randint(1, V, size=(400, W)).astype("int32")
    nxt = np.random.randint(0, V, size=(400,))
    y = to_categorical(nxt, num_classes=V)
    ii = layers.Input((D,)); it = layers.Dense(256, activation="relu")(ii)
    isq = layers.Input((W,)); e = layers.Embedding(V, 64)(isq)
    r = layers.LSTM(256, return_sequences=True)(e)
    d = layers.TimeDistributed(layers.Dense(W))(r)
    d = layers.Flatten()(d)
    c = layers.concatenate([it, d])
    c = layers.Dense(512, activation="relu")(c); c = layers.Dropout(.5)(c)
    c = layers.Dense(256, activation="relu")(c)
    o = layers.Dense(V, activation="softmax")(c)
    m = Model([ii, isq], o)
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["acc"])
    def gen():
        while True:
            for i in range(0, 400, 32):
                yield ([emb[i:i+32], seq[i:i+32]], y[i:i+32])
    t = time.time()
    m.fit(gen(), steps_per_epoch=13, epochs=2, verbose=1)
    print(f"    26 steps: {time.time()-t:.0f}s")

def g6_roundtrip():
    from tensorflow.keras.models import load_model
    for f in ("dog-breed-classifier-densenet121.h5", "dog-breed-classifier-vgg16.h5"):
        p = f"{CLEAN}/01-dog-breed-classifier/models/{f}"
        if not os.path.exists(p):
            print(f"    skip {f} (absent)"); continue
        m = load_model(p)
        feed = []
        for inp in m.inputs:
            shape = [4] + [int(x) for x in inp.shape[1:]]
            feed.append(np.random.rand(*shape).astype(inp.dtype.as_numpy_dtype))
        m.predict(feed, verbose=0)
        print(f"    {f}: load+predict OK ({len(m.inputs)} inputs)")

def _g7_worker(name, q):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    try:
        {"g5": g5_caption_lstm, "g4": g4_densenet_finetune}[name]()
        q.put(name + ":ok")
    except Exception as e:
        q.put(name + f":fail:{type(e).__name__}:{e}")

def g7_concurrent():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    a = ctx.Process(target=_g7_worker, args=("g5", q)); a.start()
    time.sleep(20)
    b = ctx.Process(target=_g7_worker, args=("g4", q)); b.start()
    a.join(3600); b.join(3600)
    res = []
    while not q.empty():
        res.append(q.get())
    print("    results:", res)
    assert all(r.endswith("ok") for r in res) and len(res) == 2, "concurrent GPU work failed"

STAGES = [("G2 cnn+batchnorm", g2_cnn_bn),
          ("G3 imagenet backbones", g3_backbones),
          ("G4 densenet finetune (real data)", g4_densenet_finetune),
          ("G5 caption LSTM via generator", g5_caption_lstm),
          ("G6 CPU-checkpoints round-trip", g6_roundtrip),
          ("G7 concurrent train+train (eval-adjacent)", g7_concurrent)]

if __name__ == "__main__":
    check_gpu()
    for name, fn in STAGES:
        print(f"\n===== {name} =====", flush=True)
        t = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time()-t:.0f}s) | {mem()}", flush=True)
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e} ({time.time()-t:.0f}s) | {mem()}", flush=True)
            sys.exit(1)
    print("\nGAUNTLET ALL PASS", flush=True)
