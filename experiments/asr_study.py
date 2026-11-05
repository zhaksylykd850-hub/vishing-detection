"""Speech-path experiment: text -> synthetic speech -> Whisper -> classifier.

    python experiments/asr_study.py prep <audio_dir>   # writes the items to synthesise
    (synthesise <audio_dir>/<id>.wav for each line of <audio_dir>/items.txt)
    python experiments/asr_study.py run <audio_dir>    # transcribes and scores
"""
import json
import os
import re
import shutil
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

RESULTS = "results_new2"
OUT = os.path.join("experiments", "results")
MAX_LEN = 100
PER_CLASS = 50

stage, audio_dir = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
items_path = os.path.join(audio_dir, "items.csv")


def prep():
    df = pd.read_csv("text_label_preprocessed.csv")[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    y = (df["label"] == "fraud").astype(int).values
    _, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    test = df.iloc[idx_te].copy()
    cyr = test["text"].str.count("[а-яА-ЯёЁ]") / test["text"].str.len()
    test = test[(cyr > 0.6) & (test["text"].str.split().str.len().between(5, 60))]
    picks = [test[test["label"] == lab].sample(PER_CLASS, random_state=42) for lab in ("fraud", "normal")]
    corpus = pd.concat(picks).assign(subset="corpus_test")
    ch = pd.read_csv(os.path.join("experiments", "challenge_set.csv"))[["text", "label"]].assign(subset="challenge")
    items = pd.concat([corpus, ch], ignore_index=True)
    items["id"] = [f"{i:03d}" for i in range(len(items))]
    items.to_csv(items_path, index=False, encoding="utf-8")
    with open(os.path.join(audio_dir, "items.txt"), "w", encoding="utf-8") as f:
        for t in items["text"]:
            f.write(re.sub(r"\s+", " ", t) + "\n")
    print(items.groupby(["subset", "label"]).size())


def normalise(t):
    t = t.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zа-я0-9 ]", " ", t)).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def run():
    import imageio_ffmpeg
    import tensorflow as tf
    import whisper
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    if shutil.which("ffmpeg") is None:
        folder = os.path.join(tempfile.gettempdir(), "vishing-ffmpeg")
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(target):
            shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), target)
        os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")

    items = pd.read_csv(items_path, dtype={"id": str})
    asr = whisper.load_model("base", device="cpu")
    transcripts = []
    for i, row in items.iterrows():
        res = asr.transcribe(os.path.join(audio_dir, row["id"] + ".wav"), language="ru", fp16=False)
        transcripts.append(res.get("text", "").strip())
        if i % 20 == 0:
            print("transcribed", i, flush=True)
    items["asr"] = transcripts

    encoder = joblib.load(os.path.join(RESULTS, "rubert_encoder.pkl"))
    ensemble = joblib.load(os.path.join(RESULTS, "best_model.pkl"))
    tok = joblib.load(os.path.join(RESULTS, "keras_tokenizer.pkl"))
    cnn = tf.keras.models.load_model(os.path.join(RESULTS, "model_CNN_LSTM_optimized.keras"))

    def score(model, texts):
        if model == "ruBERT + Ensemble":
            return ensemble.predict_proba(encoder.encode(list(texts), convert_to_numpy=True))[:, 1]
        seq = pad_sequences(tok.texts_to_sequences(list(texts)), maxlen=MAX_LEN, padding="post", truncating="post")
        return cnn.predict(seq, verbose=0).flatten()

    items["cer"] = [
        edit_distance(normalise(a), normalise(b)) / max(1, len(normalise(a)))
        for a, b in zip(items["text"], items["asr"])
    ]
    items["wer"] = [
        edit_distance(normalise(a).split(), normalise(b).split()) / max(1, len(normalise(a).split()))
        for a, b in zip(items["text"], items["asr"])
    ]
    report = {}
    y = (items["label"] == "fraud").astype(int).values
    for model in ("ruBERT + Ensemble", "CNN-LSTM"):
        for view, col in (("text", "text"), ("asr", "asr")):
            items[f"{model}|{view}"] = score(model, items[col])
        for subset in ("corpus_test", "challenge"):
            m = (items["subset"] == subset).values
            block = {}
            for view in ("text", "asr"):
                p = (items.loc[m, f"{model}|{view}"].values >= 0.5).astype(int)
                yy = y[m]
                block[view] = {
                    "recall": recall_score(yy, p, zero_division=0),
                    "precision": precision_score(yy, p, zero_division=0),
                    "f1": f1_score(yy, p, zero_division=0),
                    "tp": int(((p == 1) & (yy == 1)).sum()), "fn": int(((p == 0) & (yy == 1)).sum()),
                    "fp": int(((p == 1) & (yy == 0)).sum()), "tn": int(((p == 0) & (yy == 0)).sum()),
                }
            a = (items.loc[m, f"{model}|text"].values >= 0.5)
            b = (items.loc[m, f"{model}|asr"].values >= 0.5)
            block["decision_flips"] = int((a != b).sum())
            report.setdefault(model, {})[subset] = block
    report["asr_quality"] = {
        s: {"n": int(g.shape[0]), "cer_mean": float(g["cer"].mean()), "wer_mean": float(g["wer"].mean()),
            "wer_median": float(g["wer"].median())}
        for s, g in items.groupby("subset")
    }
    items.to_csv(os.path.join(OUT, "asr_predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "asr_study.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=1))


prep() if stage == "prep" else run()
