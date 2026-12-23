from __future__ import annotations

import argparse
import csv
import json
import math
import logging
import time
from pathlib import Path

import numpy as np

from ..core.backend import (
    backend_name,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from ..core.optimizers import Adam
from .crystal_data import (
    collate_graphs,
    energy_within_threshold_curve,
    load_or_build_graphs,
    rbf_parameters,
    regression_metrics,
    stratified_split,
)
from .crystal_model import CrystalGNN

DEFAULT_DATA_DIR = Path("data/raw/idao2022/dichalcogenides_public")
DEFAULT_OUTPUT_DIR = Path("outputs/lab6_idao2022_gnn")
logger = logging.getLogger(__name__)


def pseudo_huber_loss_and_gradient(prediction, target, delta: float = 0.05):

    xp = get_array_module()
    difference = prediction - target
    root = xp.sqrt(difference * difference + delta * delta)
    loss = float(xp.mean(root - delta))
    gradient = difference / root / difference.size
    return loss, gradient


def mse_loss_and_gradient(prediction, target):
    xp = get_array_module()
    difference = prediction - target
    loss = float(xp.mean(difference * difference))
    gradient = 2.0 * difference / difference.size
    return loss, gradient


def parse_args():
    parser = argparse.ArgumentParser(description="Crystal GNN for IDAO-2022 band gap regression.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--array-backend", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--composition-residual", action="store_true")
    parser.set_defaults(cutoff=4.0, n_rbf=32, d_model=32, n_layers=2,
                        head_hidden=128, dropout=0.05,
                        loss="mse", huber_delta=1.0, lr=1e-3, min_lr=1e-4,
                        warmup_epochs=3, weight_decay=1e-5, grad_clip=5.0,
                        patience=20, min_delta=1e-5, train_ratio=0.7, val_ratio=0.15)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def model_state(model) -> dict[str, np.ndarray]:
    return {
        f"param_{index:03d}": np.array(to_numpy(param.data), copy=True)
        for index, param in enumerate(model.parameters())
    }


def load_model_state(model, state: dict[str, np.ndarray]) -> None:
    xp = get_array_module()
    for index, param in enumerate(model.parameters()):
        param.data[...] = xp.asarray(state[f"param_{index:03d}"])


def clip_gradients(params, max_norm: float) -> float:
    xp = get_array_module()
    total = 0.0
    for param in params:
        total += float(xp.sum(param.grad * param.grad))
    norm = math.sqrt(total)
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for param in params:
            param.grad *= scale
    return norm


def learning_rate_at(epoch: int, args) -> float:
    if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
        return args.lr * (epoch + 1) / args.warmup_epochs
    progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
    progress = min(max(progress, 0.0), 1.0)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


def iterate_batches(indices, batch_size, rng, shuffle: bool):
    indices = np.asarray(indices)
    if shuffle:
        indices = indices[rng.permutation(len(indices))]
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def evaluate(model, graphs, indices, args, centers, width, target_mean, target_std, offsets=None):
    model.eval()
    xp = get_array_module()
    predictions = []
    targets = []
    losses = []
    for batch_indices in iterate_batches(indices, args.batch_size, None, False):
        batch = collate_graphs([graphs[index] for index in batch_indices], centers, width, args.cutoff)
        y = np.asarray(batch["y"], dtype=float).reshape(-1, 1)
        y_device = xp.asarray(y)
        offset = 0 if offsets is None else offsets[batch_indices, None]
        y_normalized = (y_device - xp.asarray(offset) - target_mean) / target_std
        prediction, _ = model(batch)
        if args.loss == "huber":
            loss, _ = pseudo_huber_loss_and_gradient(prediction, y_normalized, args.huber_delta)
        else:
            loss, _ = mse_loss_and_gradient(prediction, y_normalized)
        losses.append(loss * y.size)
        predictions.append((to_numpy(prediction) * target_std + target_mean + offset).reshape(-1))
        targets.append(y.reshape(-1))
    prediction = np.concatenate(predictions) if predictions else np.empty(0)
    target = np.concatenate(targets) if targets else np.empty(0)
    return prediction, target, float(sum(losses) / target.size) if target.size else float("nan")


def composition_key(graph) -> tuple[int, ...]:
    n_atoms = len(graph.z)
    return tuple(int(round(value * n_atoms)) for value in graph.counts)


def composition_label(key: tuple[int, ...]) -> str:
    mo, s, se, w = key
    return f"Mo{mo} S{s} Se{se} W{w}"


def composition_baseline(graphs, train_indices, test_indices):

    group_values: dict[tuple[int, ...], list[float]] = {}
    for index in train_indices:
        graph = graphs[int(index)]
        group_values.setdefault(composition_key(graph), []).append(graph.target)
    means = {key: float(np.mean(values)) for key, values in group_values.items()}
    fallback = float(np.mean([graphs[int(index)].target for index in train_indices]))
    prediction = []
    target = []
    for index in test_indices:
        graph = graphs[int(index)]
        prediction.append(means.get(composition_key(graph), fallback))
        target.append(graph.target)
    return np.asarray(prediction), np.asarray(target)


def composition_ridge_baseline(graphs, train_indices, test_indices, ridge: float = 1e-2):

    def design(indices):
        rows = []
        for index in indices:
            graph = graphs[int(index)]
            rows.append(np.concatenate([[1.0], graph.global_features]))
        return np.asarray(rows, dtype=float)

    train_x = design(train_indices)
    train_y = np.asarray([graphs[int(index)].target for index in train_indices])
    test_x = design(test_indices)
    test_y = np.asarray([graphs[int(index)].target for index in test_indices])
    penalty = ridge * np.eye(train_x.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train_x.T @ train_x + penalty, train_x.T @ train_y)
    return test_x @ weights, test_y


def per_composition_metrics(graphs, indices, prediction, target):
    rows: dict[tuple[int, ...], list[float]] = {}
    for index, pred, true in zip(indices, prediction, target):
        key = composition_key(graphs[int(index)])
        rows.setdefault(key, []).append(abs(float(pred) - float(true)))
    result = []
    for key, errors in sorted(rows.items(), key=lambda item: len(item[1]), reverse=True):
        result.append(
            {
                "composition": composition_label(key),
                "n": len(errors),
                "mae": float(np.mean(errors)),
                "ewt": float(np.mean(np.asarray(errors) < 0.02)),
            }
        )
    return result


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_loss_curve(history, path: Path) -> None:
    plt = _pyplot()
    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(epochs, [row["train_loss"] for row in history], label="train loss")
    axis.plot(epochs, [row["val_loss"] for row in history], label="val loss")
    axis.set_xlabel("epoch")
    axis.set_ylabel("MSE (standardised target)")
    axis.grid(alpha=0.3)
    twin = axis.twinx()
    twin.plot(epochs, [row["val_mae"] for row in history], color="tab:green", alpha=0.7, label="val MAE")
    twin.set_ylabel("val MAE, eV")
    lines, labels = axis.get_legend_handles_labels()
    lines2, labels2 = twin.get_legend_handles_labels()
    axis.legend(lines + lines2, labels + labels2, loc="upper right")
    axis.set_title("Crystal GNN training")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_prediction_plot(target, prediction, metrics, path: Path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(5.8, 5.4))
    axis.scatter(target, prediction, s=16, alpha=0.65, edgecolors="none")
    low = float(min(target.min(), prediction.min())) - 0.05
    high = float(max(target.max(), prediction.max())) + 0.05
    axis.plot([low, high], [low, high], "k--", linewidth=1, label="ideal")
    axis.fill_between([low, high], [low - 0.02, high - 0.02], [low + 0.02, high + 0.02],
                      color="tab:green", alpha=0.15, label="±0.02 eV")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_xlabel("DFT band gap, eV")
    axis.set_ylabel("predicted band gap, eV")
    axis.set_title(
        f"Test: MAE={metrics['mae']:.3f} eV, R²={metrics['r2']:.3f}, EwT={metrics['ewt']:.3f}"
    )
    axis.legend(loc="upper left")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_error_histogram(target, prediction, path: Path) -> None:
    plt = _pyplot()
    errors = prediction - target
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.hist(errors, bins=45, color="tab:blue", alpha=0.8)
    axis.axvline(0.0, color="black", linestyle="--", linewidth=1)
    axis.axvline(-0.02, color="tab:green", linestyle=":", linewidth=1)
    axis.axvline(0.02, color="tab:green", linestyle=":", linewidth=1)
    axis.set_xlabel("prediction error, eV")
    axis.set_ylabel("structures")
    axis.set_title(f"Error distribution (mean={errors.mean():+.3f}, MAE={np.mean(np.abs(errors)):.3f})")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_ewt_curve(target, prediction, path: Path) -> None:
    plt = _pyplot()
    thresholds, fractions = energy_within_threshold_curve(target, prediction)
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(thresholds, fractions, color="tab:purple", linewidth=2)
    axis.axvline(0.02, color="tab:green", linestyle="--", linewidth=1, label="ε = 0.02 eV")
    value = float(np.mean(np.abs(prediction - target) < 0.02))
    axis.scatter([0.02], [value], color="tab:green", zorder=5)
    axis.annotate(f"EwT={value:.3f}", (0.02, value), xytext=(8, -14),
                  textcoords="offset points", color="tab:green")
    axis.set_xlabel("tolerance ε, eV")
    axis.set_ylabel("fraction within threshold")
    axis.set_title("Energy-within-Threshold curve")
    axis.set_ylim(0.0, 1.02)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_composition_plot(rows, path: Path) -> None:
    plt = _pyplot()
    rows = [row for row in rows if row["n"] >= 5][:12]
    rows = list(reversed(rows))
    figure, axis = plt.subplots(figsize=(8.5, max(3.0, 0.42 * len(rows) + 1.5)))
    positions = np.arange(len(rows))
    axis.barh(positions, [row["mae"] for row in rows], color="tab:orange", alpha=0.85)
    axis.set_yticks(positions)
    axis.set_yticklabels([f"{row['composition']} (n={row['n']})" for row in rows], fontsize=8)
    axis.axvline(0.02, color="tab:green", linestyle="--", linewidth=1)
    axis.set_xlabel("test MAE, eV")
    axis.set_title("MAE by composition (top groups, n≥5)")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    import mlflow

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.output_dir / "training.log", mode="w", encoding="utf-8")
    ], force=True)
    mlflow.set_experiment("uwulm-lab6-crystal-gnn")
    with mlflow.start_run(run_name="composition-residual" if args.composition_residual else "direct-gnn"):
        train(args, mlflow)


def train(args, mlflow):
    set_seed(args.seed)
    set_array_backend(args.array_backend)
    xp = get_array_module()
    logger.info(f"backend: {backend_name()}")
    logger.info(f"loading structures from {args.data_dir}")
    graphs = load_or_build_graphs(
        args.data_dir,
        cutoff=args.cutoff,
        n_rbf=args.n_rbf,
    )
    logger.info(f"graphs: {len(graphs)}")
    centers, width = rbf_parameters(args.cutoff, args.n_rbf)

    train_indices, val_indices, test_indices = stratified_split(
        graphs, args.train_ratio, args.val_ratio, args.seed
    )
    feature_matrix = np.stack([graph.global_features for graph in graphs])
    feature_mean = feature_matrix[train_indices].mean(axis=0)
    feature_std = feature_matrix[train_indices].std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    for graph, features in zip(graphs, (feature_matrix - feature_mean) / feature_std):
        graph.global_features = features

    logger.info(
        f"split: train={len(train_indices)} val={len(val_indices)} test={len(test_indices)}"
    )

    train_targets = np.asarray([graphs[int(index)].target for index in train_indices])
    offsets = None
    if args.composition_residual:
        offsets, _ = composition_baseline(graphs, train_indices, np.arange(len(graphs)))
        train_targets = train_targets - offsets[train_indices]
        with open(args.output_dir / "composition_offsets.csv", "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "offset"])
            writer.writerows((graph.graph_id, offset) for graph, offset in zip(graphs, offsets))
    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std())
    if target_std <= 0:
        target_std = 1.0

    global_dim = int(graphs[0].global_features.size)
    edge_dim = args.n_rbf + 1
    model = CrystalGNN(
        d_model=args.d_model,
        n_layers=args.n_layers,
        head_hidden=args.head_hidden,
        dropout=args.dropout,
        edge_dim=edge_dim,
        global_dim=global_dim,
        seed=args.seed,
    )
    n_parameters = sum(int(param.data.size) for param in model.parameters())
    logger.info(f"parameters: {n_parameters}")
    mlflow.log_params({key: str(value) for key, value in vars(args).items()})
    mlflow.log_params({"backend": backend_name(), "n_parameters": n_parameters,
                       "train_size": len(train_indices), "val_size": len(val_indices),
                       "test_size": len(test_indices)})
    np.savez_compressed(args.output_dir / "split.npz",
                        train=[graphs[i].graph_id for i in train_indices],
                        val=[graphs[i].graph_id for i in val_indices],
                        test=[graphs[i].graph_id for i in test_indices])

    optimizer = Adam(
        lr=args.lr,
        params=model.parameters(),
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    history = []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        learning_rate = learning_rate_at(epoch, args)
        optimizer.lr = learning_rate
        model.train()
        train_losses = []
        grad_norms = []

        for batch_indices in iterate_batches(train_indices, args.batch_size, rng, True):
            batch = collate_graphs(
                [graphs[int(index)] for index in batch_indices],
                centers,
                width,
                args.cutoff,
            )
            y = xp.asarray(np.asarray(batch["y"], dtype=float).reshape(-1, 1))
            offset = 0 if offsets is None else xp.asarray(offsets[batch_indices, None])
            y_normalized = (y - offset - target_mean) / target_std
            prediction, _ = model(batch)
            if args.loss == "huber":
                loss, gradient = pseudo_huber_loss_and_gradient(
                    prediction, y_normalized, args.huber_delta
                )
            else:
                loss, gradient = mse_loss_and_gradient(prediction, y_normalized)

            for parameter in model.parameters():
                parameter.grad.fill(0.0)
            model.backward(gradient)
            grad_norms.append(clip_gradients(model.parameters(), args.grad_clip))
            optimizer.step()
            train_losses.append(loss)

        val_prediction, val_target, val_loss = evaluate(
            model, graphs, val_indices, args, centers, width, target_mean, target_std, offsets
        )
        val_metrics = regression_metrics(val_prediction, val_target)
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        row = {
            "epoch": epoch + 1,
            "lr": learning_rate,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "val_ewt": val_metrics["ewt"],
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "seconds": time.time() - epoch_start,
        }
        history.append(row)
        mlflow.log_metrics({key: value for key, value in row.items() if key != "epoch"}, step=epoch + 1)
        marker = ""
        if val_metrics["mse"] < best_val_mse - args.min_delta:
            best_val_mse = val_metrics["mse"]
            best_epoch = epoch + 1
            best_state = model_state(model)
            marker = " *"
        logger.info(
            f"epoch {epoch + 1:03d} | lr {learning_rate:.2e} | train {train_loss:.4f} "
            f"| val {val_loss:.4f} | MAE {val_metrics['mae']:.4f} "
            f"| R2 {val_metrics['r2']:.4f} | EwT {val_metrics['ewt']:.3f} "
            f"| {row['seconds']:.1f}s{marker}",
        )
        if epoch + 1 - best_epoch >= args.patience:
            logger.info(f"early stopping at epoch {epoch + 1} (best epoch {best_epoch})")
            break

    if best_state is not None:
        load_model_state(model, best_state)
    train_prediction, train_target, _ = evaluate(
        model, graphs, train_indices, args, centers, width, target_mean, target_std, offsets
    )
    val_prediction, val_target, _ = evaluate(
        model, graphs, val_indices, args, centers, width, target_mean, target_std, offsets
    )
    test_prediction, test_target, _ = evaluate(
        model, graphs, test_indices, args, centers, width, target_mean, target_std, offsets
    )
    test_metrics = regression_metrics(test_prediction, test_target)
    train_metrics = regression_metrics(train_prediction, train_target)
    val_metrics = regression_metrics(val_prediction, val_target)

    group_prediction, group_target = composition_baseline(graphs, train_indices, test_indices)
    group_metrics = regression_metrics(group_prediction, group_target)
    ridge_prediction, ridge_target = composition_ridge_baseline(
        graphs, train_indices, test_indices
    )
    ridge_metrics = regression_metrics(ridge_prediction, ridge_target)
    composition_rows = per_composition_metrics(
        graphs, test_indices, test_prediction, test_target
    )


    history_path = args.output_dir / "history.csv"
    with open(history_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    prediction_path = args.output_dir / "predictions.csv"
    with open(prediction_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "true", "predicted", "error"])
        for index, pred, true in zip(test_indices, test_prediction, test_target):
            writer.writerow([graphs[int(index)].graph_id, f"{true:.6f}", f"{pred:.6f}", f"{pred - true:.6f}"])

    model_path = args.output_dir / "best_model.npz"
    if best_state is not None:
        np.savez_compressed(model_path, **best_state, feature_mean=feature_mean,
                            feature_std=feature_std, target_mean=target_mean, target_std=target_std)

    save_loss_curve(history, args.output_dir / "loss_curve.png")
    save_prediction_plot(test_target, test_prediction, test_metrics, args.output_dir / "pred_vs_true.png")
    save_error_histogram(test_target, test_prediction, args.output_dir / "error_histogram.png")
    save_ewt_curve(test_target, test_prediction, args.output_dir / "ewt_curve.png")
    save_composition_plot(composition_rows, args.output_dir / "composition_mae.png")

    serializable_args = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    payload = {
        "config": serializable_args,
        "backend": backend_name(),
        "n_parameters": n_parameters,
        "n_graphs": len(graphs),
        "target_mean": target_mean,
        "target_std": target_std,
        "split": {
            "train": len(train_indices),
            "val": len(val_indices),
            "test": len(test_indices),
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": time.time() - start_time,
        "test": test_metrics,
        "val": val_metrics,
        "train": train_metrics,
        "baseline_composition_mean": group_metrics,
        "baseline_composition_ridge": ridge_metrics,
        "per_composition": composition_rows,
    }
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    for split_name, metrics in [("test", test_metrics), ("val", val_metrics), ("train", train_metrics),
                                ("composition_mean", group_metrics), ("composition_ridge", ridge_metrics)]:
        mlflow.log_metrics({f"{split_name}_{key}": value for key, value in metrics.items()})
    for row in composition_rows:
        key = row["composition"].replace(" ", "_")
        mlflow.log_metrics({f"composition/{key}/mae": row["mae"],
                            f"composition/{key}/ewt": row["ewt"],
                            f"composition/{key}/n": row["n"]})
    mlflow.log_metric("best_epoch", best_epoch)
    logger.info("\n=== test ===")
    logger.info(
        f"MAE {test_metrics['mae']:.4f} | RMSE {test_metrics['rmse']:.4f} "
        f"| R2 {test_metrics['r2']:.4f} | EwT {test_metrics['ewt']:.4f}"
    )
    logger.info(
        f"composition mean baseline: MAE {group_metrics['mae']:.4f} "
        f"| EwT {group_metrics['ewt']:.4f}"
    )
    logger.info(
        f"composition ridge baseline: MAE {ridge_metrics['mae']:.4f} "
        f"| EwT {ridge_metrics['ewt']:.4f}"
    )
    logger.info(f"artifacts: {args.output_dir.resolve()}")
    if args.composition_residual:
        mlflow.log_artifact(str(args.output_dir / "composition_offsets.csv"))
    for name in ("history.csv", "predictions.csv", "best_model.npz", "split.npz", "metrics.json",
                 "loss_curve.png", "pred_vs_true.png", "error_histogram.png", "ewt_curve.png",
                 "composition_mae.png", "training.log"):
        mlflow.log_artifact(str(args.output_dir / name))


if __name__ == "__main__":
    main()
