import pandas as pd

df = pd.read_csv("merged_dataset.csv")
print("start", len(df))
a = df[["text", "label"]].dropna()
a["text"] = a["text"].astype(str).str.strip()
a = a[(a["text"] != "") & (a["text"] != "nan")]
print("after empty", len(a), "removed", len(df) - len(a))
b = a.drop_duplicates(subset="text")
print("after duplicates", len(b), "removed", len(a) - len(b))
c = b[b["text"].str.split().str.len() >= 3]
print("after short", len(c), "removed", len(b) - len(c))
print(c["label"].value_counts().to_dict())
