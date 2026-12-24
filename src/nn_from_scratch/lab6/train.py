import argparse
import logging
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from ..core.autograd import Tensor
from ..core.backend import set_array_backend, to_numpy
from ..core.optimizers import Adam
from .data import collate_graphs, load_graphs, regression_metrics, stratified_split
from .model import GCN


BATCH_SIZE = 32
SEED = 42


def batches(indices):
    for start in range(0, len(indices), BATCH_SIZE):
        yield indices[start : start + BATCH_SIZE]


def evaluate(model, graphs, features, indices, mean, std):
    return (
        np.concatenate(
            [
                to_numpy(
                    model(collate_graphs([graphs[i] for i in batch], features[batch])).data
                ).ravel()
                for batch in batches(indices)
            ]
        )
        * std
        + mean
    )


def composition_baseline(graphs, targets, train):
    keys = [tuple(np.bincount(g.z, minlength=5)[1:]) for g in graphs]
    groups = {}
    for i in train:
        groups.setdefault(keys[i], []).append(targets[i])
    means = {key: np.mean(values) for key, values in groups.items()}
    baseline = np.asarray([means.get(key, targets[train].mean()) for key in keys], dtype=np.float32)
    labels = ["Mo%d S%d Se%d W%d" % key for key in keys]

    return baseline, labels


def report(output, history, true, predicted, groups):
    error = predicted - true
    frame = pd.DataFrame({"composition": groups, "error": error, "absolute_error": abs(error)})
    stats = frame.groupby("composition")["absolute_error"].agg(["count", "mean"])
    stats.rename(columns={"mean": "mae"}).to_csv(output / "composition_mae.csv")

    for name, row in stats.iterrows():
        key = name.replace(" ", "_")
        mlflow.log_metrics(
            {f"composition/{key}/mae": row["mean"], f"composition/{key}/n": row["count"]}
        )

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(history.train_loss, label="train")
    axes[0, 0].plot(history.val_loss, label="validation")
    axes[0, 0].set(xlabel="Epoch", ylabel="MSE (eV²)")
    axes[0, 0].legend()

    axes[0, 1].scatter(true, predicted, s=12, alpha=0.7)
    low, high = min(true.min(), predicted.min()), max(true.max(), predicted.max())
    axes[0, 1].plot([low, high], [low, high], "k--")
    axes[0, 1].set(xlabel="True band gap (eV)", ylabel="Predicted band gap (eV)")

    axes[1, 0].hist(error, bins=40)
    axes[1, 0].set(xlabel="Error (eV)", ylabel="Structures")

    threshold = np.linspace(0, 0.3, 121)
    axes[1, 1].plot(threshold, (abs(error[:, None]) < threshold).mean(axis=0))
    axes[1, 1].set(xlabel="Error threshold (eV)", ylabel="Fraction within threshold")

    fig.tight_layout()
    fig.savefig(output / "regression.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    stats.sort_values("count", ascending=False).head(12)["mean"].sort_values().plot.barh(ax=axis)
    axis.set(xlabel="MAE (eV)", ylabel="Composition")
    fig.tight_layout()
    fig.savefig(output / "composition_mae.png", dpi=140)
    plt.close(fig)


def train(args):
    xp = set_array_backend(args.array_backend)
    xp.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    graphs = load_graphs(args.data_dir)

    train_idx, val_idx, test_idx = stratified_split(graphs)
    target = np.asarray([g.target for g in graphs], np.float32)
    features = np.asarray([g.global_features for g in graphs], np.float32)

    feature_mean, feature_std = features[train_idx].mean(0), features[train_idx].std(0)
    feature_std[feature_std < 1e-6] = 1
    features = (features - feature_mean) / feature_std

    composition, labels = composition_baseline(graphs, target, train_idx)
    mean, std = target[train_idx].mean(), target[train_idx].std()

    model = GCN()
    optimizer = Adam(1e-3, model.parameters(), weight_decay=1e-5)

    mlflow.log_params(
        {
            **vars(args),
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "parameters": sum(p.data.size for p in model.parameters()),
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "test_size": len(test_idx),
        }
    )

    history, best_loss = [], float("inf")
    for epoch in range(args.epochs):
        start = time.perf_counter()
        optimizer.lr = 1e-4 + 0.0009 * 0.5 * (1 + np.cos(np.pi * epoch / args.epochs))
        losses = []

        for batch in batches(rng.permutation(train_idx)):
            y = Tensor(((target[batch] - mean) / std).reshape(-1, 1))
            prediction = model(collate_graphs([graphs[i] for i in batch], features[batch]))
            loss = ((prediction - y) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.extend([float(loss.data) * std**2] * len(batch))

        predicted = evaluate(model, graphs, features, val_idx, mean, std)
        metrics = regression_metrics(predicted, target[val_idx])

        row = {
            "train_loss": float(np.mean(losses)),
            "val_loss": metrics["mse"],
            "val_mae": metrics["mae"],
            "val_rmse": metrics["rmse"],
            "val_r2": metrics["r2"],
            "val_ewt": metrics["ewt"],
            "lr": optimizer.lr,
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        mlflow.log_metrics(row, step=epoch + 1)
        logging.info(
            "epoch %03d train %.5f val %.5f R2 %.5f %.1fs",
            epoch + 1,
            row["train_loss"],
            row["val_loss"],
            metrics["r2"],
            row["seconds"],
        )

        if metrics["mse"] < best_loss:
            best_loss, best_epoch = metrics["mse"], epoch + 1
            best_weights = [to_numpy(p.data).copy() for p in model.parameters()]

    for p, weight in zip(model.parameters(), best_weights):
        p.data[...] = xp.asarray(weight)
    results = {}

    for name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        prediction = evaluate(model, graphs, features, indices, mean, std)
        results[name] = regression_metrics(prediction, target[indices])
        prefix = "best_val" if name == "val" else name
        mlflow.log_metrics({f"{prefix}_{key}": value for key, value in results[name].items()})

    baseline = regression_metrics(composition[test_idx], target[test_idx])
    mlflow.log_metrics({f"composition_mean_{key}": value for key, value in baseline.items()})
    mlflow.log_metric("best_epoch", best_epoch)

    output = args.output_dir
    (output / "metrics.json").write_text(
        json.dumps({**results, "composition_mean": baseline, "best_epoch": best_epoch}, indent=2),
        encoding="utf-8",
    )

    history = pd.DataFrame(history)
    history.to_csv(output / "history.csv", index=False)
    pd.DataFrame(
        {
            "id": [graphs[i].graph_id for i in test_idx],
            "target": target[test_idx],
            "prediction": prediction,
            "error": prediction - target[test_idx],
        }
    ).to_csv(output / "predictions.csv", index=False)

    np.savez_compressed(
        output / "split.npz",
        train=[graphs[i].graph_id for i in train_idx],
        val=[graphs[i].graph_id for i in val_idx],
        test=[graphs[i].graph_id for i in test_idx],
    )
    np.savez_compressed(
        output / "best_model.npz",
        *best_weights,
        features_mean=feature_mean,
        features_std=feature_std,
        target_mean=mean,
        target_std=std,
    )

    report(output, history, target[test_idx], prediction, np.asarray(labels)[test_idx])
    logging.info(
        "best epoch %d test %s composition baseline %s", best_epoch, results["test"], baseline
    )
    mlflow.log_artifacts(str(output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/raw/idao2022/dichalcogenides_public")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab6"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--array-backend", default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output_dir / "training.log", mode="w"),
        ],
        force=True,
    )
    mlflow.set_experiment("uwulm-lab6-crystal-gnn")
    with mlflow.start_run(run_name="gcn"):
        train(args)


if __name__ == "__main__":
    main()
