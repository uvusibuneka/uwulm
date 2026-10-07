import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from uwulm.data.toxic_comments import (
    ToxicCommentsDataset,
    Vocabulary,
    deduplicate_toxic_comments,
    load_toxic_comments,
)
from uwulm.model.transformer import ToxicTransformer
from uwulm.training.train_transformer import (
    best_f1_threshold,
    classification_metrics,
    iterate_batches,
    predictions_from_scores,
    save_error_analysis,
    save_evaluation_plots,
    softmax_numpy,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Average probabilities from Lab 5 transformer checkpoints.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab5_xavier_ensemble"))
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--pooling", choices=("mean", "max", "cls", "attn", "meanmax"), default="meanmax")
    parser.add_argument("--jk", choices=("none", "concat"), default="concat")
    parser.add_argument("--deduplicate", choices=("none", "max", "drop"), default="max")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--threshold-grid-size", type=int, default=181)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_dataset(frame, vocabulary, max_length):
    return ToxicCommentsDataset(
        texts=frame["text"].tolist(),
        labels=frame["label"].tolist(),
        vocabulary=vocabulary,
        max_length=max_length,
        use_text_features=False,
        vectorizer="word",
    )


def load_model(args, vocabulary, checkpoint):
    model = ToxicTransformer(
        vocab_size=len(vocabulary),
        max_len=args.max_length,
        d_model=args.d_model,
        n_heads=args.heads,
        d_ff=args.d_ff,
        n_layers=args.layers,
        dropout=0.0,
        pooling=args.pooling,
        jk=args.jk,
        feature_dim=0,
    )
    state = np.load(checkpoint)
    for i, param in enumerate(model.parameters()):
        param.data[...] = state[f"param_{i}"]
    model.eval()
    return model


def score_model(model, dataset, batch_size):
    labels = []
    scores = []
    for batch in iterate_batches(dataset, batch_size, shuffle=False):
        logits = model(batch["input_ids"], batch.get("text_features"))
        scores.extend(softmax_numpy(logits.data)[:, 1].tolist())
        labels.extend(batch["label"].tolist())
    return np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights = args.weights or [1.0] * len(args.checkpoints)
    if len(weights) != len(args.checkpoints):
        raise ValueError("--weights length must match --checkpoints length")

    data = load_toxic_comments(args.data)
    if args.deduplicate != "none":
        data = deduplicate_toxic_comments(data, conflict_strategy=args.deduplicate)
    train_val_frame, test_frame = train_test_split(
        data,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=data["label"],
    )
    train_frame, val_frame = train_test_split(
        train_val_frame,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=train_val_frame["label"],
    )
    vocabulary = Vocabulary.build(
        train_frame["text"].tolist(),
        min_frequency=args.min_frequency,
        vectorizer="word",
    )
    val_dataset = make_dataset(val_frame, vocabulary, args.max_length)
    test_dataset = make_dataset(test_frame, vocabulary, args.max_length)

    val_total = None
    test_total = None
    val_labels = None
    test_labels = None
    for checkpoint, weight in zip(args.checkpoints, weights):
        model = load_model(args, vocabulary, checkpoint)
        val_labels, val_scores = score_model(model, val_dataset, args.batch_size)
        test_labels, test_scores = score_model(model, test_dataset, args.batch_size)
        val_total = val_scores * weight if val_total is None else val_total + val_scores * weight
        test_total = test_scores * weight if test_total is None else test_total + test_scores * weight

    total_weight = float(np.sum(weights))
    val_scores = val_total / total_weight
    test_scores = test_total / total_weight
    threshold, val_f1 = best_f1_threshold(
        val_labels,
        val_scores,
        grid_size=args.threshold_grid_size,
    )
    predictions = predictions_from_scores(test_scores, threshold)
    metrics = classification_metrics(test_labels, predictions, test_scores)
    metrics["threshold"] = threshold
    metrics["val_best_f1_at_threshold"] = val_f1
    metrics["checkpoints"] = [str(path) for path in args.checkpoints]
    metrics["weights"] = weights

    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame(
        {
            "text": test_frame["text"].tolist(),
            "true": test_labels,
            "pred": predictions,
            "score_toxic": test_scores,
        }
    ).to_csv(args.output_dir / "predictions.csv", index=False)
    save_evaluation_plots(test_labels, predictions, test_scores, args.output_dir)
    save_error_analysis(
        test_frame["text"].tolist(),
        test_labels,
        predictions,
        test_scores,
        args.output_dir,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
