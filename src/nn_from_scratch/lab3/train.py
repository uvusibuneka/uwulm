import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from tqdm import tqdm

from nn_from_scratch.core.autograd import Tensor
from nn_from_scratch.core.datasets import DataLoader
from nn_from_scratch.core.optimizers import Adam
from nn_from_scratch.lab3.data import SequenceDataset
from nn_from_scratch.lab3.model import UsageModel

TARGET_COLUMN = "Usage_kWh"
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

def load_steel_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Steel dataset was not found: {path}")

    data = pd.read_csv(path)
    data["date"] = pd.to_datetime(data["date"], dayfirst=True, errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date").set_index("date")
    return data

def cyclical(values, period):
    radians = 2.0 * np.pi * values / period
    return np.sin(radians), np.cos(radians)

def make_supervised_features(data: pd.DataFrame, contract_kwh: float) -> tuple[pd.DataFrame, pd.Series]:
    frame = data.copy()
    frame["hour"] = frame.index.hour + frame.index.minute / 60.0
    frame["dayofweek"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_weekend"] = (frame["WeekStatus"].astype(str).str.lower() == "weekend").astype(float)

    frame["hour_sin"], frame["hour_cos"] = cyclical(frame["hour"], 24.0)
    frame["dow_sin"], frame["dow_cos"] = cyclical(frame["dayofweek"], 7.0)
    frame["month_sin"], frame["month_cos"] = cyclical(frame["month"], 12.0)

    for lag in (1, 2, 4, 8, 24, 96, 672):
        frame[f"usage_lag_{lag}"] = frame[TARGET_COLUMN].shift(lag)

    frame["contract_ratio_lag_1"] = frame["usage_lag_1"] / contract_kwh
    frame["contract_margin_lag_1"] = 1.0 - frame["contract_ratio_lag_1"]
    frame["contract_excess_lag_1"] = np.maximum(frame["contract_ratio_lag_1"] - 1.0, 0.0)

    for window in (4, 24, 96, 672):
        shifted = frame[TARGET_COLUMN].shift(1)
        frame[f"usage_roll_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"usage_roll_std_{window}"] = shifted.rolling(window).std()

    load_dummies = pd.get_dummies(frame["Load_Type"], prefix="load", dtype=float)
    weekday_dummies = pd.get_dummies(frame["Day_of_week"], prefix="day", dtype=float)
    frame = pd.concat([frame, load_dummies, weekday_dummies], axis=1)

    feature_columns = [
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "CO2(tCO2)",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
        "NSM",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]
    feature_columns += [column for column in frame.columns if column.startswith("usage_lag_")]
    feature_columns += [column for column in frame.columns if column.startswith("usage_roll_")]
    feature_columns += [column for column in frame.columns if column.startswith("contract_")]
    feature_columns += [column for column in frame.columns if column.startswith("load_")]
    feature_columns += [column for column in frame.columns if column.startswith("day_")]

    supervised = frame[feature_columns + [TARGET_COLUMN]].dropna().copy()
    return supervised[feature_columns], supervised[TARGET_COLUMN]

def circular_month_splits(index, train_months, max_folds):
    periods = index.to_period("M")
    months = list(periods.unique().sort_values())
    if train_months < 1 or train_months >= len(months):
        raise ValueError("Training window must contain fewer months than the dataset.")
    for i, month in enumerate(months[:max_folds]):
        train_month_order = [months[(i + 1 + j) % len(months)] for j in range(train_months)]
        train_index = np.concatenate([np.flatnonzero(periods == m) for m in train_month_order])
        val_index = np.flatnonzero(periods == month)
        yield train_index, val_index, {
            "fold": i + 1,
            "train_start": index[train_index[0]],
            "train_end": index[train_index[-1]],
            "val_start": index[val_index[0]],
            "val_end": index[val_index[-1]],
            "train_label": ",".join(map(str, train_month_order)),
            "val_label": str(month),
        }

def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_true - y_pred
    mse = float(np.mean(error ** 2))
    ss_res = float(np.sum(error ** 2))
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
            total += float(np.sum(parameter.grad ** 2))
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

def make_sequence_arrays(features, target, row_order, context_length):
    ordered_features = features.iloc[row_order].to_numpy(dtype=np.float64)
    ordered_target = target.iloc[row_order].to_numpy(dtype=np.float64)
    sequences = np.stack([
        ordered_features[start + 1:start + context_length + 1]
        for start in range(len(row_order) - context_length)
    ])
    return sequences, ordered_target[context_length:], row_order[context_length:]

def standardize_fold(
    X: pd.DataFrame,
    y: pd.Series,
    train_index: np.ndarray,
) -> tuple[pd.DataFrame, pd.Series, float, float]:
    train_features = X.iloc[train_index]
    feature_mean = train_features.mean()
    feature_std = train_features.std().replace(0.0, 1.0).fillna(1.0)
    X_scaled = (X - feature_mean) / feature_std

    y_train = y.iloc[train_index].to_numpy(dtype=np.float64)
    target_mean = float(y_train.mean())
    target_std = float(y_train.std())
    if target_std < 1e-12:
        target_std = 1.0
    y_scaled = (y - target_mean) / target_std
    return X_scaled, y_scaled, target_mean, target_std

def save_loss_plot(history: pd.DataFrame, path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="train")
    plt.plot(history["epoch"], history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def save_overall_loss_plot(history: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = (
        history
        .groupby(["model", "epoch"])[["train_loss", "val_loss"]]
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(10, 6))
    for model in summary["model"].unique():
        model_history = summary[summary["model"] == model]
        plt.plot(model_history["epoch"], model_history["train_loss"], linestyle="-", label=f"{model} train")
        plt.plot(model_history["epoch"], model_history["val_loss"], linestyle="--", label=f"{model} val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Recurrent CCV Training Curves")
    plt.grid(alpha=0.3)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def roc_points(y_true_binary, scores):
    y_true_binary = np.asarray(y_true_binary, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)
    y_sorted = y_true_binary[order]
    scores_sorted = scores[order]
    positives = max(int(y_sorted.sum()), 1)
    negatives = max(int(len(y_sorted) - y_sorted.sum()), 1)
    tpr = [0.0]
    fpr = [0.0]
    thresholds = [float("inf")]
    tp = 0
    fp = 0
    last_score = None
    for label, score in zip(y_sorted, scores_sorted):
        if last_score is not None and score != last_score:
            tpr.append(tp / positives)
            fpr.append(fp / negatives)
            thresholds.append(float(last_score))
        if label == 1:
            tp += 1
        else:
            fp += 1
        last_score = score
    tpr.append(tp / positives)
    fpr.append(fp / negatives)
    thresholds.append(float(last_score) if last_score is not None else float("-inf"))
    return np.asarray(fpr), np.asarray(tpr), np.asarray(thresholds)

def auc_trapezoid(fpr, tpr):
    order = np.argsort(fpr)
    sorted_fpr = fpr[order]
    sorted_tpr = tpr[order]
    widths = np.diff(sorted_fpr)
    heights = (sorted_tpr[:-1] + sorted_tpr[1:]) * 0.5
    return float(np.sum(widths * heights))

def save_roc_plot(predictions: pd.DataFrame, output_dir: Path, contract_kwh: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    y_binary = (predictions["true"].to_numpy(dtype=float) > contract_kwh).astype(int)
    roc_rows = []
    plt.figure(figsize=(7, 6))
    for column in [c for c in predictions.columns if c.startswith("pred_")]:
        fpr, tpr, thresholds = roc_points(y_binary, predictions[column].to_numpy(dtype=float))
        auc_value = auc_trapezoid(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{column} AUC={auc_value:.3f}")
        roc_rows.extend(
            {
                "model": column.removeprefix("pred_"),
                "fpr": float(x),
                "tpr": float(y),
                "threshold": float(threshold),
                "auc": auc_value,
            }
            for x, y, threshold in zip(fpr, tpr, thresholds)
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC for high-load event Usage_kWh > {contract_kwh:g}")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()
    pd.DataFrame(roc_rows).to_csv(output_dir / "roc_curve.csv", index=False)

def train_model(name, x_train, y_train, x_val, y_val, args, fold):
    np.random.seed(42 + fold)
    model = UsageModel(x_train.shape[2], args.hidden_size, recurrent_type=name,
                       mlp_size=args.mlp_size, skip_last_input=True, linear_residual=False)
    params = model.parameters()
    optimizer = Adam(lr=args.lr, params=params)
    loader = DataLoader(SequenceDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    best_state = [p.data.copy() for p in params]
    best_loss = float("inf")
    stale = 0
    rows = []
    epochs = tqdm(range(1, args.epochs + 1), desc=f"fold {fold:02d} {name}",
                  leave=False, disable=args.no_progress)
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
        rows.append({"fold": fold, "model": name, "epoch": epoch,
                     "train_loss": train_loss, "val_loss": val_loss})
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
    save_loss_plot(history, args.output_dir / "plots" / f"fold_{fold:02d}_{name}_loss.png",
                   title=f"Fold {fold:02d} {name} loss")
    return model, history


def predict(model, x, batch_size):
    return np.concatenate([model(Tensor(batch)).data.reshape(-1)
                           for batch in DataLoader(SequenceDataset(x), batch_size=batch_size)])


def run_cv(X, y, args):
    metrics, predictions, histories = [], [], []
    splits = circular_month_splits(X.index, args.train_months, args.max_folds)
    for train_index, val_index, fold_info in splits:
        fold = fold_info["fold"]
        X_scaled, y_scaled, target_mean, target_std = standardize_fold(X, y, train_index)
        x_train, y_train, _ = make_sequence_arrays(X_scaled, y_scaled, train_index, args.context_length)
        val_order = np.concatenate([train_index[-args.context_length:], val_index])
        x_val, y_val_scaled, val_rows = make_sequence_arrays(X_scaled, y_scaled, val_order, args.context_length)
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
        predictions.append(pd.DataFrame({"date": X.index[val_rows], "fold": fold,
                                         "val_label": fold_info["val_label"], "true": y_val,
                                         **{f"pred_{name}": values for name, values in fold_predictions.items()},
                                         "pred_ensemble_mean": mean}))
    return (pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True),
            pd.concat(histories, ignore_index=True))

def add_weighted_ensemble(
    fold_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    base_models = [
        model
        for model in fold_metrics["model"].unique()
        if model != "ensemble_mean"
    ]
    mean_rmse = fold_metrics[fold_metrics["model"].isin(base_models)].groupby("model")["rmse"].mean()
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

def add_stitched_axis(predictions: pd.DataFrame) -> pd.DataFrame:
    stitched = predictions.sort_values(["fold", "date"]).reset_index(drop=True).copy()
    stitched["ccv_step"] = np.arange(len(stitched), dtype=int)
    stitched["date_label"] = stitched["date"].astype(str)
    return stitched

def save_cv_plot(predictions, output_path):
    fig = go.Figure()
    columns = ["true"] + [c for c in predictions if c.startswith("pred_")]
    for column in columns:
        fig.add_scatter(x=predictions["ccv_step"], y=predictions[column], mode="lines",
                        name=column, customdata=predictions[["date_label", "fold", "val_label"]],
                        hovertemplate="date=%{customdata[0]}<br>fold=%{customdata[1]}<br>"
                                      "val=%{customdata[2]}<br>%{y:.3f}<extra></extra>")
    fig.update_layout(title="Lab 3 validation predictions", xaxis_title="CCV step",
                      yaxis_title="Usage_kWh", hovermode="x unified")
    fig.write_html(output_path)


def save_usage_plots(data, predictions, path):
    usage = data[TARGET_COLUMN]
    for name, group in [("date", usage.index.date), ("month", usage.index.month), ("hour", usage.index.hour)]:
        plt.figure(figsize=(10, 4))
        usage.groupby(group).mean().plot()
        plt.xlabel(name)
        plt.ylabel(TARGET_COLUMN)
        plt.tight_layout()
        plt.savefig(path / f"usage_by_{name}.png", dpi=150)
        plt.close()
    for column in [c for c in predictions if c.startswith("pred_")]:
        plt.figure(figsize=(10, 4))
        plt.plot(predictions["ccv_step"], predictions["true"], label="true", alpha=0.7)
        plt.plot(predictions["ccv_step"], predictions[column], label=column, alpha=0.7)
        plt.xlabel("CCV step")
        plt.ylabel(TARGET_COLUMN)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path / f"pred_vs_true_{column}.png", dpi=150)
        plt.close()

def main():
    args = parse_args()
    for directory in (args.output_dir, args.output_dir / "logs", args.output_dir / "plots"):
        directory.mkdir(parents=True, exist_ok=True)
    data = load_steel_data(args.data)
    X, y = make_supervised_features(data, contract_kwh=150.0)
    metrics, predictions, history = run_cv(X, y, args)
    metrics, predictions, weights = add_weighted_ensemble(metrics, predictions)
    predictions = add_stitched_axis(predictions)
    metric_columns = ["fold", "model", "train_start", "train_end", "val_start", "val_end",
                      "train_label", "val_label", "mae", "mse", "rmse", "r2"]
    metrics[metric_columns].to_csv(args.output_dir / "sliding_window_fold_metrics.csv", index=False)
    predictions.to_csv(args.output_dir / "sliding_window_predictions.csv", index=False)
    history.to_csv(args.output_dir / "training_log.csv", index=False)
    summary = metrics.groupby("model")[["mae", "mse", "rmse", "r2"]].mean().sort_values("rmse")
    summary.to_csv(args.output_dir / "sliding_window_metrics_summary.csv")
    config = vars(args) | {"data": str(args.data), "output_dir": str(args.output_dir),
                           "models": MODELS, "val_months": 1, "step_months": 1,
                           "contract_kwh": 150.0, "seed": 42}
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
