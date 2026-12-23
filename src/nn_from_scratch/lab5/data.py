import re
from pathlib import Path

import pandas as pd


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_toxic_comments(path: str | Path):
    data = pd.read_csv(path, usecols=["comment", "toxic"])
    data = data.rename(columns={"comment": "text", "toxic": "label"}).dropna()
    data["label"] = data["label"].astype(int)
    return data


def deduplicate_toxic_comments(data, conflict_strategy="drop"):
    data = data.copy()
    data["normalized_text"] = data["text"].map(normalize_text)
    grouped = data.groupby("normalized_text", as_index=False)
    if conflict_strategy == "drop":
        data = grouped.filter(lambda group: group["label"].nunique() == 1)
    result = data.groupby("normalized_text", as_index=False).agg(text=("text", "first"), label=("label", "max"))
    return result[["text", "label"]].reset_index(drop=True)
