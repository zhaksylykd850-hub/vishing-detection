"""Model footprint and CPU latency for the deployment comparison.

    python experiments/deployment_cost.py <audio_dir>
<audio_dir> holds the WAV files produced for asr_study.py.
"""
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
import wave

import joblib
import numpy as np
import pandas as pd

RESULTS = "results_new2"
OUT = os.path.join("experiments", "results")
MAX_LEN = 100
N_TEXTS = 200
N_CLIPS = 30
audio_dir = sys.argv[1]


def mb(path):
    return round(os.path.getsize(path) / 1e6, 1)


def stats(values):
    ordered = sorted(values)
    return {
        "median_ms": round(statistics.median(values) * 1000, 1),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))] * 1000, 1),
    }


df = pd.read_csv("text_label_preprocessed.csv")["text"].dropna().astype(str)
texts = df.sample(N_TEXTS, random_state=42).tolist()

# ruBERT + Ensemble ---------------------------------------------------------------------
start = time.perf_counter()
encoder = joblib.load(os.path.join(RESULTS, "best_model_rubert.pkl"))
ensemble = joblib.load(os.path.join(RESULTS, "best_model.pkl"))
load_ensemble = time.perf_counter() - start
ensemble.predict_proba(encoder.encode(texts[:1], convert_to_numpy=True))
times = []
for t in texts:
    start = time.perf_counter()
    ensemble.predict_proba(encoder.encode([t], convert_to_numpy=True))
    times.append(time.perf_counter() - start)
ensemble_latency = stats(times)
del encoder, ensemble

# CNN-LSTM ------------------------------------------------------------------------------
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

start = time.perf_counter()
cnn = tf.keras.models.load_model(os.path.join(RESULTS, "model_CNN_LSTM_optimized.keras"))
tok = joblib.load(os.path.join(RESULTS, "keras_tokenizer.pkl"))
load_cnn = time.perf_counter() - start
seq = lambda t: pad_sequences(tok.texts_to_sequences([t]), maxlen=MAX_LEN, padding="post", truncating="post")
cnn(seq(texts[0]), training=False)
times = []
for t in texts:
    start = time.perf_counter()
    cnn(seq(t), training=False).numpy()
    times.append(time.perf_counter() - start)
cnn_latency = stats(times)

# Whisper -------------------------------------------------------------------------------
import imageio_ffmpeg
import whisper

if shutil.which("ffmpeg") is None:
    folder = os.path.join(tempfile.gettempdir(), "vishing-ffmpeg")
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not os.path.exists(target):
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), target)
    os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")

asr = whisper.load_model("base", device="cpu")
clips = sorted(f for f in os.listdir(audio_dir) if f.endswith(".wav"))
step = max(1, len(clips) // N_CLIPS)
clips = clips[::step][:N_CLIPS]
asr.transcribe(os.path.join(audio_dir, clips[0]), language="ru", fp16=False)
durations, elapsed = [], []
for clip in clips:
    path = os.path.join(audio_dir, clip)
    with wave.open(path) as w:
        durations.append(w.getnframes() / w.getframerate())
    start = time.perf_counter()
    asr.transcribe(path, language="ru", fp16=False)
    elapsed.append(time.perf_counter() - start)

report = {
    "size_mb": {
        "ensemble_classifier": mb(os.path.join(RESULTS, "best_model.pkl")),
        "rubert_encoder": mb(os.path.join(RESULTS, "best_model_rubert.pkl")),
        "cnn_lstm": mb(os.path.join(RESULTS, "model_CNN_LSTM_optimized.keras")),
        "keras_tokenizer": mb(os.path.join(RESULTS, "keras_tokenizer.pkl")),
        "whisper_base": mb(os.path.expanduser("~/.cache/whisper/base.pt")),
        "android_debug_apk": mb("MyFraudDetectionApplication/app/build/outputs/apk/debug/app-debug.apk"),
    },
    "load_s": {"ensemble": round(load_ensemble, 1), "cnn_lstm": round(load_cnn, 1)},
    "latency": {"ensemble": ensemble_latency, "cnn_lstm": cnn_latency, "texts": N_TEXTS},
    "whisper": {
        "clips": len(clips),
        "median_audio_s": round(statistics.median(durations), 1),
        "median_transcribe_s": round(statistics.median(elapsed), 2),
        "real_time_factor": round(sum(elapsed) / sum(durations), 3),
    },
}
with open(os.path.join(OUT, "deployment_cost.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=1))
