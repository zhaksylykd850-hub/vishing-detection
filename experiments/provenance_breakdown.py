"""Held-out performance of the saved ensemble by origin of the fraud text."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("text_label_preprocessed.csv")[["text", "label"]].dropna()
df["text"] = df["text"].astype(str).str.strip()
y = (df["label"] == "fraud").astype(int).values
_, idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)

own = set(pd.read_csv("fraud_new_100.csv")["text"].astype(str).str.strip())
synthetic = pd.concat([
    pd.read_csv(os.path.join("notUsableFiles", f))
    for f in ("fraud_dataset_combined_2000.csv", "fraud_dataset_synthetic_final.csv")
], ignore_index=True)
own |= set(synthetic["text"].astype(str).str.strip())
df["authored"] = df["text"].isin(own)

prob = joblib.load("results_new2/best_model.pkl").predict_proba(np.load("results_new2/test_embeddings.npy"))[:, 1]
test = df.iloc[idx].assign(pred=(prob >= 0.5).astype(int))

report = {
    "all": df.groupby(["label", "authored"]).size().rename("rows").reset_index().to_dict("records"),
    "test": {},
}
fraud = test[test["label"] == "fraud"]
for name, part in (("authored", fraud[fraud["authored"]]), ("remainder", fraud[~fraud["authored"]])):
    report["test"][name] = {"n": int(len(part)), "recall": float(part["pred"].mean())}
normal = test[test["label"] == "normal"]
report["test"]["normal_fp"] = {"n": int(len(normal)), "fp": int(normal["pred"].sum())}
print(json.dumps(report, ensure_ascii=False, indent=1))

ch = pd.read_csv("experiments/results/asr_predictions.csv", dtype={"id": str})
ch = ch[ch["subset"] == "challenge"]
print(ch.groupby("label")[["ruBERT + Ensemble|text", "ruBERT + Ensemble|asr"]].mean().round(3))
for _, r in ch.iterrows():
    wrong = (r["ruBERT + Ensemble|text"] >= 0.5) != (r["label"] == "fraud")
    wrong2 = (r["ruBERT + Ensemble|asr"] >= 0.5) != (r["label"] == "fraud")
    if wrong or wrong2:
        print(r["label"], round(r["ruBERT + Ensemble|text"], 3), round(r["ruBERT + Ensemble|asr"], 3), "|", r["text"][:90])
