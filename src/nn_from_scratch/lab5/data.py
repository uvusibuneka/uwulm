import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_toxic_comments(path: str | Path):
    data = pd.read_csv(path, usecols=["comment", "toxic"])
    data = data.rename(columns={"comment": "text", "toxic": "label"}).dropna()
    data["label"] = data["label"].astype(int)
    return data


def deduplicate_toxic_comments(data):
    data = data.copy()
    data["normalized_text"] = data["text"].map(normalize_text)
    grouped = data.groupby("normalized_text", as_index=False)

    data = grouped.filter(lambda group: group["label"].nunique() == 1)
    result = data.groupby("normalized_text", as_index=False).agg(
        text=("text", "first"), label=("label", "max")
    )
    return result[["text", "label"]].reset_index(drop=True)


def split_data(path):
    frame = deduplicate_toxic_comments(load_toxic_comments(path))
    frame['text'] = frame.text.map(normalize_text)
    frame = frame[frame.text.str.len() > 0].reset_index(drop=True)
    development, test = train_test_split(
        frame, test_size=0.15, random_state=42, stratify=frame.label
    )
    train, val = train_test_split(
        development, test_size=0.176470588, random_state=42, stratify=development.label
    )

    return [part.reset_index(drop=True) for part in (train, val, test)]


def lexical_features(train, val, test):
    vectorizer = CountVectorizer(
        analyzer='char', ngram_range=(3, 5), min_df=2, max_features=120000, binary=True
    )
    matrices = [
        vectorizer.fit_transform(train.text),
        vectorizer.transform(val.text),
        vectorizer.transform(test.text),
    ]
    labels = train.label.to_numpy()

    def ratios(matrix, y):
        positive = np.asarray(matrix[y == 1].sum(axis=0)).ravel() + 1
        negative = np.asarray(matrix[y == 0].sum(axis=0)).ravel() + 1
        return np.log(positive / (sum(y == 1) + 1)) - np.log(negative / (sum(y == 0) + 1))

    def score(matrix, weights):
        counts = np.asarray(matrix.sum(axis=1)).ravel().clip(1)
        weighted = np.asarray(matrix @ weights).ravel()
        return np.stack((weighted / counts, weighted / np.sqrt(counts), np.log1p(counts)), axis=1)

    features = np.zeros((len(train), 3))
    for fit, hold in StratifiedKFold(5, shuffle=True, random_state=42).split(labels, labels):
        features[hold] = score(matrices[0][hold], ratios(matrices[0][fit], labels[fit]))
    weights = ratios(matrices[0], labels)
    mean, std = features.mean(axis=0), features.std(axis=0).clip(1e-6)
    return [
        (part - mean).astype('float32') / std.astype('float32')
        for part in (features, score(matrices[1], weights), score(matrices[2], weights))
    ], (vectorizer, weights, mean, std)


def encode(bpe, frame, length):
    sequences = [bpe.encode(text) for text in frame.text]
    result = np.zeros((len(frame), length), dtype=np.int32)

    for i, sequence in enumerate(sequences):
        if len(sequence) > length:
            sequence = sequence[: length // 2] + sequence[-(length - length // 2) :]
        result[i, : len(sequence)] = np.asarray(sequence) + 1

    return (
        result,
        np.mean([len(seq) for seq in sequences]),
        np.mean([len(seq) > length for seq in sequences]),
    )
