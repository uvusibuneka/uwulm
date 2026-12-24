from pathlib import Path

import numpy as np
import pandas as pd

from ..core.datasets import Dataset


TARGET_COLUMN = "Usage_kWh"


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray | None = None):
        if y is not None and len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, key):
        if self.y is None:
            return self.x[key]
        return self.x[key], self.y[key]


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


def make_supervised_features(
    data: pd.DataFrame, contract_kwh: float
) -> tuple[pd.DataFrame, pd.Series]:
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
        yield (
            train_index,
            val_index,
            {
                "fold": i + 1,
                "train_start": index[train_index[0]],
                "train_end": index[train_index[-1]],
                "val_start": index[val_index[0]],
                "val_end": index[val_index[-1]],
                "train_label": ",".join(map(str, train_month_order)),
                "val_label": str(month),
            },
        )


def make_sequence_arrays(features, target, row_order, context_length):
    ordered_features = features.iloc[row_order].to_numpy(dtype=np.float64)
    ordered_target = target.iloc[row_order].to_numpy(dtype=np.float64)
    sequences = np.stack(
        [
            ordered_features[start + 1 : start + context_length + 1]
            for start in range(len(row_order) - context_length)
        ]
    )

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


def add_stitched_axis(predictions: pd.DataFrame) -> pd.DataFrame:
    stitched = predictions.sort_values(["fold", "date"]).reset_index(drop=True).copy()
    stitched["ccv_step"] = np.arange(len(stitched), dtype=int)
    stitched["date_label"] = stitched["date"].astype(str)
    return stitched
