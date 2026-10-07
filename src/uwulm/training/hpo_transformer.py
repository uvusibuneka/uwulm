import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Small HPO runner for lab 5 transformer.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab5_hpo"))
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--build-loss-landscape", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def trial_grid():
    lrs = [3e-4, 5e-4]
    warmups = [1, 2, 3]
    dropouts = [0.1, 0.15]
    poolings = ["attn", "meanmax"]
    contrastive = [0.0, 0.02]
    for lr, warmup, dropout, pooling, contrastive_weight in product(
        lrs,
        warmups,
        dropouts,
        poolings,
        contrastive,
    ):
        yield {
            "lr": lr,
            "warmup_epochs": warmup,
            "dropout": dropout,
            "pooling": pooling,
            "contrastive_weight": contrastive_weight,
        }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for trial_id, params in enumerate(trial_grid(), start=1):
        if trial_id > args.max_trials:
            break
        trial_dir = args.output_dir / f"trial_{trial_id:03d}"
        command = [
            sys.executable,
            "-m",
            "uwulm.training.train_transformer",
            "--data",
            str(args.data),
            "--output-dir",
            str(trial_dir),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--loss",
            "focal",
            "--jk",
            "concat",
            "--scheduler",
            "cosine",
            "--hard-example-mining",
            "--build-loss-landscape" if args.build_loss_landscape else "--no-build-loss-landscape",
        ]
        for key, value in params.items():
            command.extend([f"--{key.replace('_', '-')}", str(value)])

        print(f"[trial {trial_id:03d}] {params}", flush=True)
        subprocess.run(command, check=True)

        with open(trial_dir / "metrics.json", encoding="utf-8") as f:
            metrics = json.load(f)
        row = {"trial": trial_id, "output_dir": str(trial_dir), **params, **metrics}
        rows.append(row)
        pd.DataFrame(rows).sort_values("f1", ascending=False).to_csv(
            args.output_dir / "hpo_summary.csv",
            index=False,
        )

    summary = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
