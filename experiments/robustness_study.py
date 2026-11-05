"""Stability, provenance and challenge-set experiments for the conference paper.

Run from the project root after train_models_new.py:
    python experiments/robustness_study.py
Results are written to experiments/results/.
"""
import json
import os
import random
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Conv1D, Dense, Dropout, Embedding, LSTM, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

warnings.filterwarnings("ignore")

RESULTS = "results_new2"
OUT = os.path.join("experiments", "results")
os.makedirs(OUT, exist_ok=True)
VOCAB_SIZE, MAX_LEN, BATCH_SIZE, EPOCHS = 15000, 100, 32, 30


def metrics(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
    }


def weights(y):
    return {0: len(y) / (2 * (y == 0).sum()), 1: len(y) / (2 * (y == 1).sum())}


def build_cnn_lstm():
    model = Sequential([
        Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Conv1D(64, kernel_size=3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def run_cnn(x_tr, y_tr, x_te, y_te, seed):
    tf.keras.utils.set_random_seed(seed)
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(x_tr)
    seq = lambda x: pad_sequences(tok.texts_to_sequences(x), maxlen=MAX_LEN, padding="post")
    model = build_cnn_lstm()
    hist = model.fit(
        seq(x_tr), y_tr, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.15,
        class_weight=weights(y_tr), verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    )
    prob = model.predict(seq(x_te), verbose=0).flatten()
    out = metrics(y_te, (prob >= 0.5).astype(int), prob)
    out["epochs"] = len(hist.history["loss"])
    return out


def build_ensemble(seed):
    return VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
            ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1)),
            ("svc", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=2000, random_state=seed))),
        ],
        voting="soft",
    )


def run_sklearn(model, e_tr, y_tr, e_te, y_te):
    model.fit(e_tr, y_tr)
    return metrics(y_te, model.predict(e_te), model.predict_proba(e_te)[:, 1])


def summary(rows):
    frame = pd.DataFrame(rows).drop(columns=["seed", "fold"], errors="ignore")
    return {c: {"mean": float(frame[c].mean()), "sd": float(frame[c].std(ddof=1)),
                "min": float(frame[c].min()), "max": float(frame[c].max())} for c in frame}


df = pd.read_csv("text_label_preprocessed.csv")[["text", "label"]].dropna()
df["text"] = df["text"].astype(str).str.strip()
X = df["text"].values
y = (df["label"] == "fraud").astype(int).values

# Rebuild the training split so the saved ruBERT embeddings line up with the rows.
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42, stratify=y)
emb = np.zeros((len(X), 768), dtype=np.float32)
emb[idx_tr] = np.load(os.path.join(RESULTS, "train_embeddings.npy"))
emb[idx_te] = np.load(os.path.join(RESULTS, "test_embeddings.npy"))

report = {"n": int(len(X)), "fraud": int(y.sum()), "normal": int((y == 0).sum())}

# 1. Provenance of the fraud class ---------------------------------------------------------
own = pd.read_csv("fraud_new_100.csv")["text"].astype(str).str.strip()
other = pd.concat([
    pd.read_csv(os.path.join("notUsableFiles", f)) for f in
    ("fraud_dataset_combined_2000.csv", "fraud_dataset_synthetic_final.csv")
], ignore_index=True)
other_text = set(other["text"].astype(str).str.strip()) if "text" in other else set()
fraud_rows = df[df["label"] == "fraud"]["text"]
report["provenance"] = {
    "fraud_rows": int(len(fraud_rows)),
    "in_fraud_new_100": int(fraud_rows.isin(set(own)).sum()),
    "in_synthetic_files": int(fraud_rows.isin(other_text).sum()),
    "in_either": int(fraud_rows.isin(set(own) | other_text).sum()),
    "with_url_or_shortcode": int(fraud_rows.str.contains(r"https?://|www\.|\b\d{5}\b", regex=True).sum()),
}
print(report["provenance"], flush=True)

# 2. Five-fold cross-validation -------------------------------------------------------------
cv = {"NB + ruBERT": [], "ruBERT + Ensemble": [], "CNN-LSTM": []}
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    cv["NB + ruBERT"].append({"fold": fold, **run_sklearn(GaussianNB(), emb[tr], y[tr], emb[te], y[te])})
    cv["ruBERT + Ensemble"].append({"fold": fold, **run_sklearn(build_ensemble(42), emb[tr], y[tr], emb[te], y[te])})
    cv["CNN-LSTM"].append({"fold": fold, **run_cnn(X[tr], y[tr], X[te], y[te], 42 + fold)})
    print("fold", fold, {k: round(v[-1]["f1"], 4) for k, v in cv.items()}, flush=True)
report["cv"] = {k: {"folds": v, "summary": summary(v)} for k, v in cv.items()}

# 3. Seed sensitivity on the original 80/20 split --------------------------------------------
seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
sens = {"ruBERT + Ensemble": [], "CNN-LSTM": []}
for seed in seeds:
    random.seed(seed)
    np.random.seed(seed)
    sens["ruBERT + Ensemble"].append({"seed": seed, **run_sklearn(build_ensemble(seed), emb[idx_tr], y[idx_tr], emb[idx_te], y[idx_te])})
    sens["CNN-LSTM"].append({"seed": seed, **run_cnn(X[idx_tr], y[idx_tr], X[idx_te], y[idx_te], seed)})
    print("seed", seed, {k: round(v[-1]["f1"], 4) for k, v in sens.items()}, flush=True)
report["seeds"] = {k: {"runs": v, "summary": summary(v)} for k, v in sens.items()}

# 4. Challenge set --------------------------------------------------------------------------
ch = pd.read_csv(os.path.join("experiments", "challenge_set.csv"))
yc = (ch["label"] == "fraud").astype(int).values
encoder = joblib.load(os.path.join(RESULTS, "rubert_encoder.pkl"))
ec = encoder.encode(ch["text"].tolist(), convert_to_numpy=True)
tok = joblib.load(os.path.join(RESULTS, "keras_tokenizer.pkl"))
cnn = tf.keras.models.load_model(os.path.join(RESULTS, "model_CNN_LSTM_optimized.keras"))
probs = {
    "NB + ruBERT": joblib.load(os.path.join(RESULTS, "model_NB_BERT.pkl")).predict_proba(ec)[:, 1],
    "ruBERT + Ensemble": joblib.load(os.path.join(RESULTS, "best_model.pkl")).predict_proba(ec)[:, 1],
    "CNN-LSTM": cnn.predict(pad_sequences(tok.texts_to_sequences(ch["text"]), maxlen=MAX_LEN, padding="post", truncating="post"), verbose=0).flatten(),
}
report["challenge"] = {}
for name, prob in probs.items():
    pred = (prob >= 0.5).astype(int)
    ch[name] = np.round(prob, 4)
    report["challenge"][name] = {
        **metrics(yc, pred, prob),
        "tp": int(((pred == 1) & (yc == 1)).sum()), "fn": int(((pred == 0) & (yc == 1)).sum()),
        "fp": int(((pred == 1) & (yc == 0)).sum()), "tn": int(((pred == 0) & (yc == 0)).sum()),
    }
ch.to_csv(os.path.join(OUT, "challenge_predictions.csv"), index=False, encoding="utf-8-sig")

with open(os.path.join(OUT, "robustness_study.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("done", flush=True)
