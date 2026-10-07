import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from tqdm import tqdm

from uwulm.model.lab3 import UsageModel
from uwulm.training.autograd import Tensor
from uwulm.training.optimizers import Adam


TARGET_COLUMN = "Usage_kWh"


@dataclass
class WindowSplit:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    train_index: np.ndarray
    val_index: np.ndarray
    train_label: str = ""
    val_label: str = ""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sliding-window cross-validation and fold ensembling for Steel Usage_kWh."
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab3_steel_cv"))
    parser.add_argument("--train-days", type=int, default=90)
    parser.add_argument("--val-days", type=int, default=14)
    parser.add_argument("--step-days", type=int, default=14)
    parser.add_argument("--train-months", type=int, default=None)
    parser.add_argument("--val-months", type=int, default=None)
    parser.add_argument("--step-months", type=int, default=None)
    parser.add_argument("--contract-kwh", type=float, default=150.0)
    parser.add_argument("--max-folds", type=int, default=12)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("rnn", "gru", "lstm", "bilstm"),
        default=["rnn", "gru", "lstm", "bilstm"],
    )
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--include-current-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--mlp-size", type=int, default=None)
    parser.add_argument("--skip-last-input", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--linear-residual", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--initialize-skip-linear", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--skip-linear-ridge", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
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


def sliding_window_splits(
    index: pd.DatetimeIndex,
    train_days: int,
    val_days: int,
    step_days: int,
    max_folds: int | None = None,
) -> list[WindowSplit]:
    splits = []
    train_delta = pd.Timedelta(days=train_days)
    val_delta = pd.Timedelta(days=val_days)
    step_delta = pd.Timedelta(days=step_days)
    cursor = index.min()
    last_time = index.max()

    while True:
        train_start = cursor
        train_end = train_start + train_delta
        val_start = train_end
        val_end = val_start + val_delta
        if val_end > last_time + pd.Timedelta(minutes=15):
            break

        train_mask = (index >= train_start) & (index < train_end)
        val_mask = (index >= val_start) & (index < val_end)
        train_index = np.flatnonzero(train_mask)
        val_index = np.flatnonzero(val_mask)

        if len(train_index) > 0 and len(val_index) > 0:
            splits.append(
                WindowSplit(
                    fold=len(splits) + 1,
                    train_start=train_start,
                    train_end=index[train_index[-1]],
                    val_start=index[val_index[0]],
                    val_end=index[val_index[-1]],
                    train_index=train_index,
                    val_index=val_index,
                )
            )
        if max_folds is not None and len(splits) >= max_folds:
            break
        cursor += step_delta

    return splits


def sliding_window_splits_by_months(
    index: pd.DatetimeIndex,
    train_months: int,
    val_months: int,
    step_months: int,
    max_folds: int | None = None,
) -> list[WindowSplit]:
    splits = []
    cursor = pd.Timestamp(index.min()).normalize().replace(day=1)
    last_time = index.max()

    while True:
        train_start = cursor
        train_end_exclusive = train_start + pd.DateOffset(months=train_months)
        val_start = train_end_exclusive
        val_end_exclusive = val_start + pd.DateOffset(months=val_months)
        if val_end_exclusive > last_time + pd.Timedelta(minutes=15):
            break

        train_mask = (index >= train_start) & (index < train_end_exclusive)
        val_mask = (index >= val_start) & (index < val_end_exclusive)
        train_index = np.flatnonzero(train_mask)
        val_index = np.flatnonzero(val_mask)

        if len(train_index) > 0 and len(val_index) > 0:
            splits.append(
                WindowSplit(
                    fold=len(splits) + 1,
                    train_start=train_start,
                    train_end=index[train_index[-1]],
                    val_start=index[val_index[0]],
                    val_end=index[val_index[-1]],
                    train_index=train_index,
                    val_index=val_index,
                    train_label=f"{train_start:%Y-%m}..{index[train_index[-1]]:%Y-%m}",
                    val_label=f"{index[val_index[0]]:%Y-%m}",
                )
            )
        if max_folds is not None and len(splits) >= max_folds:
            break
        cursor += pd.DateOffset(months=step_months)

    return splits


def _period_range(start: pd.Period, length: int) -> list[pd.Period]:
    return [start + offset for offset in range(length)]


def _period_label(periods: list[pd.Period]) -> str:
    return ",".join(str(period) for period in periods)


def circular_month_splits(
    index: pd.DatetimeIndex,
    train_months: int,
    val_months: int,
    step_months: int,
    max_folds: int | None = None,
) -> list[WindowSplit]:
    periods = pd.PeriodIndex(index, freq="M")
    unique_periods = list(pd.PeriodIndex(periods.unique()).sort_values())
    total_months = len(unique_periods)
    if train_months + val_months > total_months:
        raise ValueError(
            "For circular month CV, train_months + val_months must not exceed "
            f"the number of months in data ({total_months})."
        )

    period_to_position = {period: position for position, period in enumerate(unique_periods)}
    splits = []
    start_positions = range(0, total_months, step_months)

    for start_position in start_positions:
        val_positions = [
            (start_position + offset) % total_months
            for offset in range(val_months)
        ]
        train_positions = [
            (start_position + val_months + offset) % total_months
            for offset in range(train_months)
        ]
        val_periods = [unique_periods[position] for position in val_positions]
        train_periods = [unique_periods[position] for position in train_positions]

        train_rank = {period: rank for rank, period in enumerate(train_periods)}
        train_mask = periods.isin(train_periods)
        val_mask = periods.isin(val_periods)

        train_frame = pd.DataFrame(
            {
                "row": np.flatnonzero(train_mask),
                "period": periods[train_mask],
                "date": index[train_mask],
            }
        )
        train_frame["period_rank"] = train_frame["period"].map(train_rank)
        train_frame = train_frame.sort_values(["period_rank", "date"])

        val_index = np.flatnonzero(val_mask)
        train_index = train_frame["row"].to_numpy(dtype=int)
        if len(train_index) == 0 or len(val_index) == 0:
            continue

        val_dates = index[val_index]
        train_dates = index[train_index]
        splits.append(
            WindowSplit(
                fold=len(splits) + 1,
                train_start=train_dates[0],
                train_end=train_dates[-1],
                val_start=val_dates[0],
                val_end=val_dates[-1],
                train_index=train_index,
                val_index=val_index,
                train_label=_period_label(train_periods),
                val_label=_period_label(val_periods),
            )
        )

        if max_folds is not None and len(splits) >= max_folds:
            break

    return splits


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


def make_sequence_arrays(
    features: pd.DataFrame,
    target: pd.Series,
    row_order: np.ndarray,
    context_length: int,
    include_current_features: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(row_order) <= context_length:
        raise ValueError("Window is too small for the selected context_length.")

    ordered_features = features.iloc[row_order].to_numpy(dtype=np.float64)
    ordered_target = target.iloc[row_order].to_numpy(dtype=np.float64)
    sample_rows = row_order[context_length:]

    if include_current_features:
        x = np.stack([
            ordered_features[start + 1:start + context_length + 1]
            for start in range(len(row_order) - context_length)
        ])
    else:
        x = np.stack([
            ordered_features[start:start + context_length]
            for start in range(len(row_order) - context_length)
        ])
    y = ordered_target[context_length:]
    return x, y, sample_rows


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


def iter_batches(x, y, batch_size, shuffle, rng):
    indices = np.arange(len(y))
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        yield x[batch], y[batch]


def snapshot_parameters(model):
    return [parameter.data.copy() for parameter in model.parameters()]


def restore_parameters(model, state):
    for parameter, value in zip(model.parameters(), state):
        parameter.data[...] = value


def predict_recurrent(model, x, batch_size, target_mean, target_std):
    predictions = []
    for start in range(0, len(x), batch_size):
        batch = x[start:start + batch_size]
        output = model(Tensor(batch))
        predictions.append(output.data.reshape(-1))
    normalized = np.concatenate(predictions)
    return normalized * target_std + target_mean


def evaluate_normalized_loss(model, x, y, batch_size):
    predictions = []
    targets = []
    for x_batch, y_batch in iter_batches(
        x,
        y,
        batch_size=batch_size,
        shuffle=False,
        rng=np.random.default_rng(0),
    ):
        output = model(Tensor(x_batch))
        predictions.append(output.data.reshape(-1))
        targets.append(y_batch.reshape(-1))
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    return float(np.mean((prediction - target) ** 2))


def save_parameters(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **{
            f"param_{index}": parameter.data
            for index, parameter in enumerate(model.parameters())
        },
    )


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


def train_recurrent_model(
    model_name: str,
    x_train,
    y_train,
    x_val,
    y_val,
    args,
    seed: int,
    fold: int,
    output_dir: Path,
):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = UsageModel(
        input_size=x_train.shape[2],
        hidden_size=args.hidden_size,
        recurrent_type=model_name,
        mlp_size=args.mlp_size,
        skip_last_input=args.skip_last_input,
        linear_residual=args.linear_residual,
    )
    if args.initialize_skip_linear and getattr(model, "skip_output", None) is not None:
        last_features = x_train[:, -1, :]
        design = np.column_stack([last_features, np.ones(len(last_features))])
        gram = design.T @ design
        penalty = np.eye(gram.shape[0]) * args.skip_linear_ridge
        penalty[-1, -1] = 0.0
        coef = np.linalg.solve(gram + penalty, design.T @ y_train.reshape(-1))
        model.skip_output.W.data[0, :] = coef[:-1]
        model.skip_output.bias.data[0, 0] = coef[-1]
        model.output.W.data[...] = 0.0
        model.output.bias.data[...] = 0.0
    optimizer = Adam(lr=args.lr, params=model.parameters())
    best_state = snapshot_parameters(model)
    best_score_loss = float("inf")
    stale_epochs = 0
    history_rows = []

    epoch_iter = range(1, args.epochs + 1)
    if args.progress:
        epoch_iter = tqdm(
            epoch_iter,
            total=args.epochs,
            desc=f"fold {fold:02d} {model_name}",
            leave=False,
        )

    for epoch in epoch_iter:
        model.train()
        train_loss_total = 0.0
        train_samples = 0
        for x_batch, y_batch in iter_batches(
            x_train,
            y_train,
            batch_size=args.batch_size,
            shuffle=True,
            rng=rng,
        ):
            optimizer.zero_grad()
            prediction = model(Tensor(x_batch))
            loss = mse_loss(prediction, y_batch)
            loss.backward()
            clip_grad_norm(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss_total += float(loss.data) * len(y_batch)
            train_samples += len(y_batch)

        model.eval()
        train_loss = train_loss_total / max(train_samples, 1)
        val_loss = evaluate_normalized_loss(model, x_val, y_val, args.batch_size)
        score_loss = val_loss
        history_rows.append(
            {
                "fold": fold,
                "model": model_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        if args.progress:
            epoch_iter.set_postfix(
                train=f"{train_loss:.4f}",
                val=f"{val_loss:.4f}",
                best=f"{best_score_loss:.4f}",
            )

        if score_loss < best_score_loss - args.min_delta:
            best_score_loss = score_loss
            best_state = snapshot_parameters(model)
            save_parameters(
                model,
                output_dir / "models" / f"fold_{fold:02d}" / f"{model_name}.npz",
            )
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    restore_parameters(model, best_state)
    history = pd.DataFrame(history_rows)
    history_path = output_dir / "logs" / f"fold_{fold:02d}_{model_name}_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(history_path, index=False)
    save_loss_plot(
        history,
        output_dir / "plots" / f"fold_{fold:02d}_{model_name}_loss.png",
        title=f"Fold {fold:02d} {model_name} loss",
    )
    return model, history


def run_sliding_cv(X: pd.DataFrame, y: pd.Series, args):
    if args.train_months is not None:
        val_months = args.val_months if args.val_months is not None else 1
        step_months = args.step_months if args.step_months is not None else val_months
        splits = circular_month_splits(
            X.index,
            train_months=args.train_months,
            val_months=val_months,
            step_months=step_months,
            max_folds=args.max_folds,
        )
    else:
        splits = sliding_window_splits(
            X.index,
            train_days=args.train_days,
            val_days=args.val_days,
            step_days=args.step_days,
            max_folds=args.max_folds,
        )
    if not splits:
        raise ValueError("No sliding-window folds were built. Reduce train/val days.")

    fold_rows = []
    prediction_frames = []
    training_histories = []

    split_iter = splits
    if args.progress:
        split_iter = tqdm(splits, desc="CCV folds", unit="fold")

    for split in split_iter:
        if args.progress:
            split_iter.set_postfix(
                fold=split.fold,
                val=split.val_label,
            )
        X_scaled, y_scaled, target_mean, target_std = standardize_fold(
            X,
            y,
            train_index=split.train_index,
        )
        x_train, y_train, _ = make_sequence_arrays(
            X_scaled,
            y_scaled,
            row_order=split.train_index,
            context_length=args.context_length,
            include_current_features=args.include_current_features,
        )
        val_order = np.concatenate([split.train_index[-args.context_length:], split.val_index])
        x_val, y_val_scaled, val_sample_rows = make_sequence_arrays(
            X_scaled,
            y_scaled,
            row_order=val_order,
            context_length=args.context_length,
            include_current_features=args.include_current_features,
        )
        y_val = y.iloc[val_sample_rows].to_numpy(dtype=float)
        fold_predictions = {}

        model_iter = args.models
        if args.progress:
            model_iter = tqdm(
                args.models,
                desc=f"fold {split.fold:02d} models",
                leave=False,
            )

        for name in model_iter:
            if args.progress:
                model_iter.set_postfix(model=name)
            model, history = train_recurrent_model(
                model_name=name,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val_scaled,
                args=args,
                seed=args.seed + split.fold,
                fold=split.fold,
                output_dir=args.output_dir,
            )
            training_histories.append(history)
            pred = predict_recurrent(
                model,
                x_val,
                batch_size=args.batch_size,
                target_mean=target_mean,
                target_std=target_std,
            )
            fold_predictions[name] = pred
            metrics = regression_metrics(y_val, pred)
            fold_rows.append(
                {
                    "fold": split.fold,
                    "model": name,
                    "train_start": split.train_start,
                    "train_end": split.train_end,
                    "val_start": split.val_start,
                    "val_end": split.val_end,
                    "train_label": split.train_label,
                    "val_label": split.val_label,
                    **metrics,
                }
            )

        ensemble_pred = np.mean(np.column_stack(list(fold_predictions.values())), axis=1)
        ensemble_metrics = regression_metrics(y_val, ensemble_pred)
        fold_rows.append(
            {
                "fold": split.fold,
                "model": "ensemble_mean",
                "train_start": split.train_start,
                "train_end": split.train_end,
                "val_start": split.val_start,
                "val_end": split.val_end,
                "train_label": split.train_label,
                "val_label": split.val_label,
                **ensemble_metrics,
            }
        )

        prediction_frame = pd.DataFrame(
            {
                "date": X.index[val_sample_rows],
                "fold": split.fold,
                "val_label": split.val_label,
                "true": y_val,
                **{f"pred_{name}": pred for name, pred in fold_predictions.items()},
                "pred_ensemble_mean": ensemble_pred,
            }
        )
        prediction_frames.append(prediction_frame)

    training_log = pd.concat(training_histories, ignore_index=True)
    return (
        pd.DataFrame(fold_rows),
        pd.concat(prediction_frames, ignore_index=True),
        training_log,
    )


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


def save_cv_plot(predictions: pd.DataFrame, output_path: Path):
    predictions = add_stitched_axis(predictions)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=predictions["ccv_step"],
            y=predictions["true"],
            mode="lines",
            name="true Usage_kWh",
            line=dict(color="#1f2937", width=1.4),
            customdata=predictions[["date_label", "fold", "val_label"]],
            hovertemplate=(
                "step=%{x}<br>date=%{customdata[0]}<br>"
                "fold=%{customdata[1]}<br>val=%{customdata[2]}<br>"
                "true=%{y:.3f}<extra></extra>"
            ),
        )
    )
    colors = [
        "#1f77b4",
        "#2ca02c",
        "#ff7f0e",
        "#d62728",
        "#9467bd",
        "#8c564b",
    ]
    prediction_columns = [
        column
        for column in predictions.columns
        if column.startswith("pred_")
    ]
    for index, column in enumerate(prediction_columns):
        color = colors[index % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=predictions["ccv_step"],
                y=predictions[column],
                mode="lines",
                name=column,
                line=dict(color=color, width=2.0 if "ensemble" in column else 1.0),
                customdata=predictions[["date_label", "fold", "val_label"]],
                hovertemplate=(
                    "step=%{x}<br>date=%{customdata[0]}<br>"
                    "fold=%{customdata[1]}<br>val=%{customdata[2]}<br>"
                    f"{column}=%{{y:.3f}}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title="Lab 3 Steel CCV Validation Predictions and Ensemble",
        xaxis_title="stitched CCV step",
        yaxis_title="Usage_kWh",
        hovermode="x unified",
        height=700,
        margin=dict(l=70, r=30, t=70, b=45),
    )
    fig.write_html(output_path)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_steel_data(args.data)
    X, y = make_supervised_features(data, contract_kwh=args.contract_kwh)
    fold_metrics, predictions, training_log = run_sliding_cv(X, y, args)
    fold_metrics, predictions, weights = add_weighted_ensemble(fold_metrics, predictions)
    predictions = add_stitched_axis(predictions)

    fold_metrics.to_csv(args.output_dir / "sliding_window_fold_metrics.csv", index=False)
    predictions.to_csv(args.output_dir / "sliding_window_predictions.csv", index=False)
    training_log.to_csv(args.output_dir / "training_log.csv", index=False)

    summary = (
        fold_metrics.groupby("model")[["mae", "mse", "rmse", "r2"]]
        .mean()
        .sort_values("rmse")
    )
    summary.to_csv(args.output_dir / "sliding_window_metrics_summary.csv")
    with open(args.output_dir / "sliding_window_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"data": str(args.data), "output_dir": str(args.output_dir)}, f, indent=2)
    with open(args.output_dir / "ensemble_weights.json", "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    save_cv_plot(predictions, args.output_dir / "sliding_window_predictions.html")
    save_overall_loss_plot(training_log, args.output_dir / "training_loss_curve.png")
    save_roc_plot(predictions, args.output_dir, args.contract_kwh)

    print(summary.to_string())
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
