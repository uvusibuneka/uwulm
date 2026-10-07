import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uwulm.data.toxic_comments import (
    TOXIC_LEXEMES,
    load_toxic_comments,
    normalize_text,
)


def count_sentences(text):
    value = str(text).strip()
    if not value:
        return 0
    parts = [part for part in __import__("re").split(r"[.!?…]+|\n+", value) if part.strip()]
    return max(1, len(parts))


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze lab 5 toxic comments dataset and errors.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--errors", type=Path, default=Path("outputs/lab5_best/errors.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab5_dataset_analysis"))
    return parser.parse_args()


def add_text_stats(frame):
    text = frame["text"].astype(str)
    lower = text.str.lower()
    frame = frame.copy()
    frame["normalized_text"] = text.map(normalize_text)
    frame["char_len"] = text.str.len()
    frame["word_len"] = text.str.split().map(len)
    frame["punct_count"] = text.str.count(r"[.,!?;:\-]")
    frame["exclam_count"] = text.str.count("!")
    frame["question_count"] = text.str.count(r"\?")
    frame["sentence_count"] = text.map(count_sentences)
    frame["digit_count"] = text.str.count(r"\d")
    frame["upper_count"] = text.map(lambda value: sum(ch.isupper() for ch in value))
    frame["upper_ratio"] = frame["upper_count"] / text.map(lambda value: max(sum(ch.isalpha() for ch in value), 1))
    frame["toxic_lexeme_hits"] = lower.map(
        lambda value: sum(1 for lexeme in TOXIC_LEXEMES if lexeme in value)
    )
    frame["url_count"] = lower.str.count(r"https?://|www\.")
    return frame


def save_histograms(frame, errors, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for column, title in [
        ("char_len", "Character Length"),
        ("word_len", "Word Length"),
        ("punct_count", "Punctuation Count"),
        ("sentence_count", "Sentence Count"),
        ("toxic_lexeme_hits", "Toxic Lexeme Hits"),
    ]:
        plt.figure(figsize=(8, 5))
        for label, part in frame.groupby("label"):
            plt.hist(part[column], bins=40, alpha=0.45, label=f"class={label}")
        plt.title(title)
        plt.xlabel(column)
        plt.ylabel("count")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.savefig(output_dir / f"{column}_by_class.png", bbox_inches="tight")
        plt.close()

        if errors is not None and column in errors:
            plt.figure(figsize=(8, 5))
            for error_type, part in errors.groupby("error_type"):
                plt.hist(part[column], bins=40, alpha=0.45, label=error_type)
            plt.title(f"{title} by Error Type")
            plt.xlabel(column)
            plt.ylabel("count")
            plt.legend()
            plt.grid(alpha=0.25)
            plt.savefig(output_dir / f"{column}_by_error_type.png", bbox_inches="tight")
            plt.close()


def describe_by_group(frame, group_column):
    numeric = [
        "char_len",
        "word_len",
        "punct_count",
        "exclam_count",
        "question_count",
        "digit_count",
        "upper_ratio",
        "toxic_lexeme_hits",
        "sentence_count",
    ]
    return (
        frame
        .groupby(group_column)[numeric]
        .agg(["count", "mean", "median", "max"])
    )


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = add_text_stats(load_toxic_comments(args.data))
    duplicate_counts = data["normalized_text"].value_counts()
    duplicate_keys = duplicate_counts[duplicate_counts > 1].index
    duplicates = data[data["normalized_text"].isin(duplicate_keys)].sort_values("normalized_text")
    conflict_counts = data.groupby("normalized_text")["label"].nunique()
    conflict_keys = conflict_counts[conflict_counts > 1].index
    conflicts = data[data["normalized_text"].isin(conflict_keys)].sort_values("normalized_text")

    errors = None
    if args.errors.exists():
        errors = pd.read_csv(args.errors)
        if "text" in errors:
            errors = add_text_stats(errors.rename(columns={"true": "label"}))
            errors.to_csv(args.output_dir / "errors_with_stats.csv", index=False)

    data.to_csv(args.output_dir / "dataset_with_stats.csv", index=False)
    duplicates.to_csv(args.output_dir / "duplicates.csv", index=False)
    conflicts.to_csv(args.output_dir / "label_conflicts.csv", index=False)
    describe_by_group(data, "label").to_csv(args.output_dir / "stats_by_label.csv")
    if errors is not None and "error_type" in errors:
        describe_by_group(errors, "error_type").to_csv(args.output_dir / "stats_by_error_type.csv")

    save_histograms(data, errors, args.output_dir)

    summary = {
        "rows": int(len(data)),
        "class_counts": {str(k): int(v) for k, v in data["label"].value_counts().sort_index().items()},
        "duplicate_rows": int(len(duplicates)),
        "duplicate_text_keys": int(len(duplicate_keys)),
        "label_conflict_rows": int(len(conflicts)),
        "label_conflict_text_keys": int(len(conflict_keys)),
        "empty_text_rows": int((data["char_len"] == 0).sum()),
        "sentence_count_mean": float(data["sentence_count"].mean()),
        "sentence_count_max": int(data["sentence_count"].max()),
    }
    if errors is not None and "error_type" in errors:
        summary["error_counts"] = {
            str(k): int(v) for k, v in errors["error_type"].value_counts().items()
        }

    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(args.output_dir / "analysis.md", "w", encoding="utf-8") as f:
        f.write("# Lab 5 Dataset and Error Analysis\n\n")
        f.write(f"- Rows: {summary['rows']}\n")
        f.write(f"- Class counts: {summary['class_counts']}\n")
        f.write(f"- Duplicate rows: {summary['duplicate_rows']}\n")
        f.write(f"- Duplicate normalized texts: {summary['duplicate_text_keys']}\n")
        f.write(f"- Label conflict rows: {summary['label_conflict_rows']}\n")
        f.write(f"- Label conflict normalized texts: {summary['label_conflict_text_keys']}\n")
        f.write(f"- Mean sentence count: {summary['sentence_count_mean']:.3f}\n")
        f.write(f"- Max sentence count: {summary['sentence_count_max']}\n\n")
        if "error_counts" in summary:
            f.write(f"- Error counts: {summary['error_counts']}\n\n")
        f.write("See CSV files and PNG histograms in this folder for the full breakdown.\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
