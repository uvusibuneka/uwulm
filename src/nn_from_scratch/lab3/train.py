import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from nn_from_scratch.core.autograd import Tensor
from nn_from_scratch.core.datasets import DataLoader
from nn_from_scratch.core.optimizers import Adam
from .data import (
    SequenceDataset,
    add_stitched_axis,
    circular_month_splits,
    load_steel_data,
    make_sequence_arrays,
    make_supervised_features,
    standardize_fold,
)
from .plots import (
    save_cv_plot,
    save_loss_plot,
    save_overall_loss_plot,
    save_roc_plot,
    save_usage_plots,
)
from nn_from_scratch.lab3.model import UsageModel

MODELS = ("rnn", "gru", "lstm")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab3"))
    parser.add_argument("--train-months", type=int, default=11)
    parser.add_argument("--max-folds", type=int, default=12)
    parser.add_argument("--context-length", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=24)
    parser.add_argument("--mlp-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-progress", action="store_true")

    return parser.parse_args()


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_true - y_pred
    mse = float(np.mean(error**2))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))

    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float("nan") if ss_tot < 1e-12 else float(1.0 - ss_res / ss_tot),
    }


def mse_loss(prediction: Tensor, target: np.ndarray):
    target_tensor = Tensor(np.asarray(target, dtype=np.float64).reshape(-1, 1))
    error = prediction - target_tensor
    return (error * error).mean()


def gradient_norm(parameters):
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(np.sum(parameter.grad**2))

    return float(np.sqrt(total))


def clip_grad_norm(parameters, max_norm: float):
    parameters = list(parameters)
    norm = gradient_norm(parameters)

    if max_norm is not None and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad *= scale

    return norm


def train_model(name, x_train, y_train, x_val, y_val, args, fold):
    np.random.seed(42 + fold)
    model = UsageModel(
        x_train.shape[2],
        args.hidden_size,
        recurrent_type=name,
        mlp_size=args.mlp_size,
        skip_last_input=True,
        linear_residual=False,
    )
    params = model.parameters()
    optimizer = Adam(lr=args.lr, params=params)

    loader = DataLoader(SequenceDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)

    best_state = [p.data.copy() for p in params]
    best_loss = float("inf")
    stale = 0
    rows = []
    epochs = tqdm(
        range(1, args.epochs + 1),
        desc=f"fold {fold:02d} {name}",
        leave=False,
        disable=args.no_progress,
    )

    for epoch in epochs:
        model.train()
        total_loss = 0.0

        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = mse_loss(model(Tensor(x_batch)), y_batch)

            loss.backward()
            clip_grad_norm(params, 5.0)
            optimizer.step()

            total_loss += float(loss.data) * len(y_batch)

        model.eval()
        train_loss = total_loss / len(y_train)
        val_pred = predict(model, x_val, args.batch_size)
        val_loss = float(np.mean((val_pred - y_val) ** 2))

        rows.append(
            {
                "fold": fold,
                "model": name,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        epochs.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = [p.data.copy() for p in params]
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    for p, value in zip(params, best_state):
        p.data[...] = value

    model_path = args.output_dir / "models" / f"fold_{fold:02d}" / f"{name}.npz"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_path, **{f"param_{i}": p.data for i, p in enumerate(params)})

    history = pd.DataFrame(rows)
    history.to_csv(args.output_dir / "logs" / f"fold_{fold:02d}_{name}_history.csv", index=False)
    save_loss_plot(
        history,
        args.output_dir / "plots" / f"fold_{fold:02d}_{name}_loss.png",
        title=f"Fold {fold:02d} {name} loss",
    )

    return model, history


def predict(model, x, batch_size):
    return np.concatenate(
        [
            model(Tensor(batch)).data.reshape(-1)
            for batch in DataLoader(SequenceDataset(x), batch_size=batch_size)
        ]
    )


def run_cv(X, y, args):
    metrics, predictions, histories = [], [], []
    splits = circular_month_splits(X.index, args.train_months, args.max_folds)

    for train_index, val_index, fold_info in splits:
        fold = fold_info["fold"]
        X_scaled, y_scaled, target_mean, target_std = standardize_fold(X, y, train_index)
        x_train, y_train, _ = make_sequence_arrays(
            X_scaled, y_scaled, train_index, args.context_length
        )

        val_order = np.concatenate([train_index[-args.context_length :], val_index])
        x_val, y_val_scaled, val_rows = make_sequence_arrays(
            X_scaled, y_scaled, val_order, args.context_length
        )
        y_val = y.iloc[val_rows].to_numpy(dtype=float)
        fold_predictions = {}

        for name in MODELS:
            model, history = train_model(name, x_train, y_train, x_val, y_val_scaled, args, fold)
            histories.append(history)
            values = predict(model, x_val, args.batch_size) * target_std + target_mean
            fold_predictions[name] = values
            metrics.append({**fold_info, "model": name, **regression_metrics(y_val, values)})

        mean = np.mean(np.column_stack(list(fold_predictions.values())), axis=1)
        metrics.append({**fold_info, "model": "ensemble_mean", **regression_metrics(y_val, mean)})
        predictions.append(
            pd.DataFrame(
                {
                    "date": X.index[val_rows],
                    "fold": fold,
                    "val_label": fold_info["val_label"],
                    "true": y_val,
                    **{f"pred_{name}": values for name, values in fold_predictions.items()},
                    "pred_ensemble_mean": mean,
                }
            )
        )

    return (
        pd.DataFrame(metrics),
        pd.concat(predictions, ignore_index=True),
        pd.concat(histories, ignore_index=True),
    )


def add_weighted_ensemble(
    fold_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    base_models = [model for model in fold_metrics["model"].unique() if model != "ensemble_mean"]
    mean_rmse = (
        fold_metrics[fold_metrics["model"].isin(base_models)].groupby("model")["rmse"].mean()
    )
    raw_weights = 1.0 / np.maximum(mean_rmse, 1e-9)
    weights = (raw_weights / raw_weights.sum()).to_dict()

    weighted_pred = np.zeros(len(predictions), dtype=float)
    for model, weight in weights.items():
        weighted_pred += predictions[f"pred_{model}"].to_numpy() * weight

    predictions = predictions.copy()
    predictions["pred_ensemble_weighted"] = weighted_pred

    weighted_rows = []
    for fold, frame in predictions.groupby("fold"):
        metrics = regression_metrics(frame["true"], frame["pred_ensemble_weighted"])
        weighted_rows.append(
            {
                "fold": int(fold),
                "model": "ensemble_weighted",
                "train_start": pd.NaT,
                "train_end": pd.NaT,
                "val_start": frame["date"].min(),
                "val_end": frame["date"].max(),
                "train_label": "",
                "val_label": str(frame["val_label"].iloc[0]) if "val_label" in frame else "",
                **metrics,
            }
        )

    fold_metrics = pd.concat([fold_metrics, pd.DataFrame(weighted_rows)], ignore_index=True)
    return fold_metrics, predictions, weights


def main():
    args = parse_args()
    for directory in (args.output_dir, args.output_dir / "logs", args.output_dir / "plots"):
        directory.mkdir(parents=True, exist_ok=True)

    data = load_steel_data(args.data)
    X, y = make_supervised_features(data, contract_kwh=150.0)
    metrics, predictions, history = run_cv(X, y, args)
    metrics, predictions, weights = add_weighted_ensemble(metrics, predictions)
    predictions = add_stitched_axis(predictions)
    metric_columns = [
        "fold",
        "model",
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "train_label",
        "val_label",
        "mae",
        "mse",
        "rmse",
        "r2",
    ]
    metrics[metric_columns].to_csv(args.output_dir / "sliding_window_fold_metrics.csv", index=False)
    predictions.to_csv(args.output_dir / "sliding_window_predictions.csv", index=False)
    history.to_csv(args.output_dir / "training_log.csv", index=False)
    summary = metrics.groupby("model")[["mae", "mse", "rmse", "r2"]].mean().sort_values("rmse")
    summary.to_csv(args.output_dir / "sliding_window_metrics_summary.csv")
    config = vars(args) | {
        "data": str(args.data),
        "output_dir": str(args.output_dir),
        "models": MODELS,
        "val_months": 1,
        "step_months": 1,
        "contract_kwh": 150.0,
        "seed": 42,
    }
    for name, values in [("sliding_window_config", config), ("ensemble_weights", weights)]:
        (args.output_dir / f"{name}.json").write_text(json.dumps(values, indent=2))
    save_cv_plot(predictions, args.output_dir / "sliding_window_predictions.html")
    save_overall_loss_plot(history, args.output_dir / "training_loss_curve.png")
    save_roc_plot(predictions, args.output_dir, 150.0)
    save_usage_plots(data, predictions, args.output_dir / "plots")
    print(summary.to_string())
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
