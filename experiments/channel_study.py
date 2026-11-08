"""Telephone-channel experiment: text -> two synthetic voices -> channel/noise -> Whisper -> classifier.

    python experiments/channel_study.py prep <audio_dir>
    (synthesise <audio_dir>/<voice>/<id>.wav for each line of <audio_dir>/items.txt, voices irina and pavel)
    python experiments/channel_study.py run <audio_dir>        # degrades, transcribes, scores
    python experiments/channel_study.py report <audio_dir>     # metrics and threshold transfer only

Channel conditions:
    clean      - TTS output resampled to 16 kHz
    phone      - 300-3400 Hz band, 8 kHz sampling, 8-bit mu-law (G.711-like), back to 16 kHz
    phone_b10  - phone + babble noise at SNR 10 dB (noise added before the channel)
    phone_b0   - phone + babble noise at SNR 0 dB
Babble noise is a mix of six utterances of the other voice that are not part of the scored item.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import time
import wave

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfilt
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

RESULTS = "results_new2"
OUT = os.path.join("experiments", "results")
MAX_LEN = 100
PER_CLASS = 100
SR = 16000
VOICES = ("irina", "pavel")
CONDITIONS = ("clean", "phone", "phone_b10", "phone_b0")
SIZE_CONDITIONS = ("clean", "phone_b10")  # tiny and small are run only here, irina only

stage, audio_dir = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
items_path = os.path.join(audio_dir, "items.csv")
trans_path = os.path.join(OUT, "channel_transcripts.csv")


def prep():
    df = pd.read_csv("text_label_preprocessed.csv")[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    y = (df["label"] == "fraud").astype(int).values
    _, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    test = df.iloc[idx_te].copy()
    cyr = test["text"].str.count("[а-яА-ЯёЁ]") / test["text"].str.len()
    test = test[(cyr > 0.6) & (test["text"].str.split().str.len().between(5, 60))]
    picks = [test[test["label"] == lab].sample(PER_CLASS, random_state=7) for lab in ("fraud", "normal")]
    corpus = pd.concat(picks).assign(subset="corpus_test")
    ch = pd.read_csv(os.path.join("experiments", "challenge_set.csv"))[["text", "label"]].assign(subset="challenge")
    items = pd.concat([corpus, ch], ignore_index=True)
    items["id"] = [f"{i:03d}" for i in range(len(items))]
    items.to_csv(items_path, index=False, encoding="utf-8")
    with open(os.path.join(audio_dir, "items.txt"), "w", encoding="utf-8") as f:
        for t in items["text"]:
            f.write(re.sub(r"\s+", " ", t) + "\n")
    print(items.groupby(["subset", "label"]).size())


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.uint8).astype(np.float32)
    x = x / 32768.0 if sw == 2 else (x - 128) / 128.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    g = np.gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def mulaw(x, mu=255):
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def phone(x):
    sos = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
    x = sosfilt(sos, x)
    x8 = resample_poly(x, 1, 2)
    peak = np.max(np.abs(x8)) + 1e-9
    x8 = mulaw(np.clip(x8 / peak * 0.9, -1, 1)) * peak / 0.9
    return resample_poly(x8, 2, 1).astype(np.float32)


def add_noise(x, noise, snr_db):
    if len(noise) < len(x):
        noise = np.tile(noise, int(np.ceil(len(x) / len(noise))))
    noise = noise[: len(x)]
    px, pn = np.mean(x ** 2) + 1e-12, np.mean(noise ** 2) + 1e-12
    return (x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def babble(other_voice_clips, exclude, rng):
    ids = [k for k in other_voice_clips if k != exclude]
    chosen = rng.choice(ids, 6, replace=False)
    n = max(len(other_voice_clips[k]) for k in chosen)
    mix = np.zeros(n, dtype=np.float32)
    for k in chosen:
        c = other_voice_clips[k]
        c = np.tile(c, int(np.ceil(n / len(c))))[:n]
        mix += c / (np.sqrt(np.mean(c ** 2)) + 1e-9)
    return mix


def degrade(clip, condition, noise):
    if condition == "clean":
        return clip
    if condition == "phone":
        return phone(clip)
    snr = 10 if condition == "phone_b10" else 0
    return phone(add_noise(clip, noise, snr))


def normalise(t):
    t = str(t).lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zа-я0-9 ]", " ", t)).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r = normalise(ref).split()
    return edit_distance(r, normalise(hyp).split()) / max(1, len(r))


def run():
    import imageio_ffmpeg
    import whisper

    if shutil.which("ffmpeg") is None:
        folder = os.path.join(tempfile.gettempdir(), "vishing-ffmpeg")
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(target):
            shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), target)
        os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")

    items = pd.read_csv(items_path, dtype={"id": str})
    clips = {v: {i: read_wav(os.path.join(audio_dir, v, i + ".wav")) for i in items["id"]} for v in VOICES}
    done = pd.read_csv(trans_path, dtype={"id": str}) if os.path.exists(trans_path) else pd.DataFrame()
    have = set(zip(done.get("id", []), done.get("voice", []), done.get("condition", []), done.get("asr_model", [])))
    jobs = [("base", v, c) for v in VOICES for c in CONDITIONS]
    jobs += [(m, "irina", c) for m in ("tiny", "small") for c in SIZE_CONDITIONS]
    rows = done.to_dict("records")
    for model_name in ("base", "tiny", "small"):
        asr = whisper.load_model(model_name, device="cpu")
        for (m, voice, cond) in [j for j in jobs if j[0] == model_name]:
            other = clips[VOICES[1 - VOICES.index(voice)]]
            for k, row in items.iterrows():
                if (row["id"], voice, cond, m) in have:
                    continue
                rng = np.random.default_rng(1000 + k)
                noise = babble(other, row["id"], rng) if cond.startswith("phone_b") else None
                audio = degrade(clips[voice][row["id"]], cond, noise)
                t0 = time.perf_counter()
                text = asr.transcribe(audio, language="ru", fp16=False).get("text", "").strip()
                rows.append({"id": row["id"], "voice": voice, "condition": cond, "asr_model": m, "asr": text,
                             "seconds": time.perf_counter() - t0, "audio_s": len(audio) / SR})
                if k % 40 == 0:
                    print(m, voice, cond, k, flush=True)
                    pd.DataFrame(rows).to_csv(trans_path, index=False, encoding="utf-8-sig")
            pd.DataFrame(rows).to_csv(trans_path, index=False, encoding="utf-8-sig")
        del asr
    report()


def best_threshold(y, p):
    """Threshold that maximises F1 on the tuning side (grid 0.05..0.95)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "tp": int(((pred == 1) & (y == 1)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "tn": int(((pred == 0) & (y == 0)).sum()),
            "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None}


def report():
    import joblib
    items = pd.read_csv(items_path, dtype={"id": str})
    tr = pd.read_csv(trans_path, dtype={"id": str}).merge(items, on="id")
    tr["asr"] = tr["asr"].fillna("")
    tr["wer"] = [wer(a, b) for a, b in zip(tr["text"], tr["asr"])]

    encoder = joblib.load(os.path.join(RESULTS, "rubert_encoder.pkl"))
    ensemble = joblib.load(os.path.join(RESULTS, "best_model.pkl"))
    tr["p"] = ensemble.predict_proba(encoder.encode(list(tr["asr"]), convert_to_numpy=True, batch_size=32))[:, 1]
    items["p"] = ensemble.predict_proba(encoder.encode(list(items["text"]), convert_to_numpy=True))[:, 1]
    tr["y"] = (tr["label"] == "fraud").astype(int)
    items["y"] = (items["label"] == "fraud").astype(int)

    rep = {"n_items": items.groupby(["subset", "label"]).size().to_dict().__repr__(), "conditions": {}}
    rep["text"] = {s: metrics(g["y"].values, g["p"].values, 0.5) for s, g in items.groupby("subset")}
    for (m, v, c), g in tr.groupby(["asr_model", "voice", "condition"]):
        key = f"{m}|{v}|{c}"
        if len(g) < len(items):
            continue
        rep["conditions"][key] = {
            "wer_mean": float(g["wer"].mean()), "wer_median": float(g["wer"].median()),
            "rtf": float(g["seconds"].sum() / g["audio_s"].sum()),
            "subsets": {s: metrics(gg["y"].values, gg["p"].values, 0.5) for s, gg in g.groupby("subset")},
        }

    # Threshold transfer: tune on one voice's base transcripts (corpus subset, all four conditions),
    # apply to the other voice. Compared with the default 0.5 and with a threshold tuned on clean text.
    base = tr[tr["asr_model"] == "base"]
    # text threshold: tuned on the rest of the held-out split (disjoint from the 200 synthesised texts)
    df = pd.read_csv("text_label_preprocessed.csv")[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    yy = (df["label"] == "fraud").astype(int).values
    _, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=yy)
    rest = df.iloc[idx_te]
    rest = rest[~rest["text"].isin(set(items["text"]))]
    p_rest = ensemble.predict_proba(encoder.encode(list(rest["text"]), convert_to_numpy=True, batch_size=32))[:, 1]
    y_rest = (rest["label"] == "fraud").astype(int).values
    t_text = best_threshold(y_rest, p_rest)
    transfer = {"threshold_tuned_on_text": t_text, "text_tuning_items": int(len(rest)),
                "text_tuning_at_0.5": metrics(y_rest, p_rest, 0.5), "text_tuning_at_t": metrics(y_rest, p_rest, t_text)}
    for tune_v in VOICES:
        test_v = VOICES[1 - VOICES.index(tune_v)]
        tune = base[(base["voice"] == tune_v) & (base["subset"] == "corpus_test")]
        t_asr = best_threshold(tune["y"].values, tune["p"].values)
        tune3 = tune[tune["condition"] != "phone_b0"]
        t_asr3 = best_threshold(tune3["y"].values, tune3["p"].values)
        res = {"threshold_tuned_on_asr": t_asr, "threshold_tuned_on_asr_no_b0": t_asr3}
        for c in CONDITIONS:
            for s in ("corpus_test", "challenge"):
                g = base[(base["voice"] == test_v) & (base["condition"] == c) & (base["subset"] == s)]
                res[f"{c}|{s}"] = {name: metrics(g["y"].values, g["p"].values, t)
                                   for name, t in (("default_0.5", 0.5), ("text_tuned", t_text),
                                                   ("asr_tuned", t_asr), ("asr_tuned_no_b0", t_asr3))}
        transfer[f"tune_{tune_v}_test_{test_v}"] = res
    rep["threshold_transfer"] = transfer

    # Three-level decision used by the server (normal < 0.45 <= suspicious < 0.75 <= fraud)
    def zone(p):
        return np.where(p >= 0.75, "fraud", np.where(p >= 0.45, "suspicious", "normal"))
    tiers = {}
    for (v, c), g in base.groupby(["voice", "condition"]):
        z = zone(g["p"].values)
        tiers[f"{v}|{c}"] = {lab: pd.Series(z[g["label"].values == lab]).value_counts().to_dict()
                             for lab in ("fraud", "normal")}
    rep["server_tiers"] = tiers

    tr.drop(columns=["text"]).to_csv(os.path.join(OUT, "channel_predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "channel_study.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=float)[:6000])


{"prep": prep, "run": run, "report": report}[stage]()
