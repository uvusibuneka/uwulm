import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..core.autograd import Tensor
from ..core.datasets import DataLoader
from ..core.optimizers import Adam
from .data import CircularTimeSeriesSplit, TimeSeriesDataset
from .model import UsageModel

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = Path("data/raw/Steel_industry_data.csv")
OUTPUT_DIR = Path("outputs/lab3_rnn")

TARGET_COLUMN = "Usage_kWh"

CONTEXT_LENGTH = 32
HIDDEN_SIZE = 32
RECURRENT_TYPE = "rnn"
USE_CONTRACT_FEATURES = True
CONTRACT_KWH = 150.0

BATCH_SIZE = 64
EPOCHS = 40

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

GRAD_CLIP = 5.0

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

PATIENCE = 7
MIN_DELTA = 1e-5

SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train NumPy/autograd RNN, GRU, or LSTM on Steel Usage_kWh."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--recurrent-type", choices=("rnn", "rmlp", "gru", "lstm"), default=RECURRENT_TYPE)
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--contract-kwh", type=float, default=CONTRACT_KWH)
    parser.add_argument("--contract-features", action=argparse.BooleanOptionalAction, default=USE_CONTRACT_FEATURES)
    return parser.parse_args()


# ============================================================
# DATA
# ============================================================


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)

    if "date" not in frame.columns:
        raise ValueError("Column 'date' was not found")

    if TARGET_COLUMN not in frame.columns:
        raise ValueError(
            f"Column '{TARGET_COLUMN}' was not found"
        )

    frame["date"] = pd.to_datetime(
        frame["date"],
        dayfirst=True,
        errors="coerce",
    )

    frame = (
        frame
        .dropna(subset=["date", TARGET_COLUMN])
        .sort_values("date")
        .reset_index(drop=True)
    )

    frame[TARGET_COLUMN] = pd.to_numeric(
        frame[TARGET_COLUMN],
        errors="coerce",
    )

    frame = (
        frame
        .dropna(subset=[TARGET_COLUMN])
        .reset_index(drop=True)
    )

    return frame


def make_split(frame: pd.DataFrame):
    """
    Используем НАШ CircularTimeSeriesSplit.

    Ищем fold:

        train = [0, ..., train_window - 1]
        val   = [train_window, ..., train_window + val_window - 1]

    Всё после validation оставляем под финальный test.
    """

    n = len(frame)

    train_window = int(n * TRAIN_RATIO)
    val_window = int(n * VAL_RATIO)

    if train_window <= CONTEXT_LENGTH:
        raise ValueError(
            "Train window must be larger than CONTEXT_LENGTH"
        )

    if val_window <= 0:
        raise ValueError("Validation window is empty")

    splitter = CircularTimeSeriesSplit(
        train_window=train_window,
        val_window=val_window,
        step=train_window,
    )

    expected_train = np.arange(
        0,
        train_window,
        dtype=int,
    )

    expected_val = np.arange(
        train_window,
        train_window + val_window,
        dtype=int,
    )

    train_indices = None
    val_indices = None

    for current_train, current_val in splitter.split(frame):
        if (
            np.array_equal(current_train, expected_train)
            and np.array_equal(current_val, expected_val)
        ):
            train_indices = current_train
            val_indices = current_val
            break

    if train_indices is None:
        raise RuntimeError(
            "Could not build the required train/validation "
            "split with CircularTimeSeriesSplit"
        )

    test_start = train_window + val_window

    test_indices = np.arange(
        test_start,
        n,
        dtype=int,
    )

    if len(test_indices) <= CONTEXT_LENGTH:
        raise ValueError(
            "Test window is too small"
        )

    return (
        train_indices,
        val_indices,
        test_indices,
    )


def normalize_series(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
):
    """
    Статистика считается ТОЛЬКО по train.
    """

    train_values = frame.loc[
        train_indices,
        TARGET_COLUMN,
    ].to_numpy(dtype=np.float64)

    mean = float(train_values.mean())
    std = float(train_values.std())

    if std < 1e-12:
        raise ValueError(
            "Training target standard deviation is zero"
        )

    normalized = (
        frame[TARGET_COLUMN].astype(np.float64) - mean
    ) / std

    return normalized, mean, std


def make_dataset(
    frame: pd.DataFrame,
    normalized: pd.Series,
    indices: np.ndarray,
    history_indices: np.ndarray | None = None,
):
    """
    Сам НЕ строит окна.

    Только выбирает нужный кусок ряда и передаёт его
    в TimeSeriesDataset.

    Уже TimeSeriesDataset делает:

        x = [t, ..., t + context_length - 1]
        y = t + context_length
    """

    if history_indices is not None:
        source_indices = np.concatenate(
            [
                history_indices,
                indices,
            ]
        )
    else:
        source_indices = indices

    values = (
        normalized
        .iloc[source_indices]
        .reset_index(drop=True)
        .astype(np.float32)
    )

    features = pd.DataFrame(
        {
            TARGET_COLUMN: values,
        }
    )
    if USE_CONTRACT_FEATURES:
        raw_usage = (
            frame[TARGET_COLUMN]
            .iloc[source_indices]
            .reset_index(drop=True)
            .astype(np.float32)
        )
        contract_ratio = raw_usage / np.float32(CONTRACT_KWH)
        features["contract_ratio"] = contract_ratio
        features["contract_margin"] = np.float32(1.0) - contract_ratio
        features["contract_excess"] = np.maximum(
            contract_ratio - np.float32(1.0),
            np.float32(0.0),
        )

    target = values.copy()

    return TimeSeriesDataset(
        data=features,
        target=target,
        context_length=CONTEXT_LENGTH,
    )


def build_dataloaders(
    frame: pd.DataFrame,
):
    train_indices, val_indices, test_indices = make_split(
        frame
    )

    normalized, target_mean, target_std = (
        normalize_series(
            frame,
            train_indices,
        )
    )

    # --------------------------------------------------------
    # TRAIN
    #
    # Внутри train TimeSeriesDataset сам делает окна.
    # --------------------------------------------------------

    train_dataset = make_dataset(
        frame=frame,
        normalized=normalized,
        indices=train_indices,
    )

    # --------------------------------------------------------
    # VALIDATION
    #
    # В validation передаём CONTEXT_LENGTH последних
    # известных train-точек как историю.
    #
    # TimeSeriesDataset сам превратит:
    #
    # history + validation
    #
    # в правильные x/y.
    # --------------------------------------------------------

    val_history = train_indices[
        -CONTEXT_LENGTH:
    ]

    val_dataset = make_dataset(
        frame=frame,
        normalized=normalized,
        indices=val_indices,
        history_indices=val_history,
    )

    # --------------------------------------------------------
    # TEST
    #
    # История test — последние известные точки перед test.
    # --------------------------------------------------------

    test_history = val_indices[
        -CONTEXT_LENGTH:
    ]

    test_dataset = make_dataset(
        frame=frame,
        normalized=normalized,
        indices=test_indices,
        history_indices=test_history,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    print(
        f"Rows: "
        f"train={len(train_indices)}, "
        f"val={len(val_indices)}, "
        f"test={len(test_indices)}"
    )

    print(
        f"Samples: "
        f"train={len(train_dataset)}, "
        f"val={len(val_dataset)}, "
        f"test={len(test_dataset)} "
        f"| context_length={CONTEXT_LENGTH}"
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        target_mean,
        target_std,
    )


# ============================================================
# LOSS
# ============================================================


def mse_loss(
    prediction: Tensor,
    target: np.ndarray,
):
    target_tensor = Tensor(
        np.asarray(
            target,
            dtype=np.float64,
        ).reshape(-1, 1)
    )

    error = prediction - target_tensor

    return (error * error).mean()


# ============================================================
# GRADIENTS
# ============================================================


def gradient_norm(parameters):
    total = 0.0

    for parameter in parameters:
        if parameter.grad is None:
            continue

        total += float(
            np.sum(parameter.grad ** 2)
        )

    return float(np.sqrt(total))


def clip_grad_norm(
    parameters,
    max_norm: float,
):
    parameters = list(parameters)

    norm = gradient_norm(parameters)

    if (
        max_norm is not None
        and norm > max_norm
    ):
        scale = max_norm / (
            norm + 1e-12
        )

        for parameter in parameters:
            if parameter.grad is None:
                continue

            parameter.grad *= scale

    return norm


# ============================================================
# MODEL STATE
# ============================================================


def snapshot_parameters(model):
    return [
        parameter.data.copy()
        for parameter in model.parameters()
    ]


def restore_parameters(
    model,
    state,
):
    for parameter, saved in zip(
        model.parameters(),
        state,
    ):
        parameter.data[...] = saved


def save_parameters(
    model,
    path: Path,
):
    state = {
        f"param_{index}": parameter.data
        for index, parameter in enumerate(
            model.parameters()
        )
    }

    np.savez(
        path,
        **state,
    )


# ============================================================
# EVALUATION
# ============================================================


def evaluate_loss(
    model,
    dataloader,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in dataloader:
        prediction = model(
            Tensor(
                np.asarray(
                    x_batch,
                    dtype=np.float64,
                )
            )
        )

        loss = mse_loss(
            prediction,
            y_batch,
        )

        batch_size = len(y_batch)

        total_loss += (
            float(loss.data)
            * batch_size
        )

        total_samples += batch_size

    if total_samples == 0:
        return float("nan")

    return total_loss / total_samples


def predict(
    model,
    dataloader,
):
    model.eval()

    predictions = []
    targets = []

    for x_batch, y_batch in dataloader:
        output = model(
            Tensor(
                np.asarray(
                    x_batch,
                    dtype=np.float64,
                )
            )
        )

        predictions.append(
            np.asarray(
                output.data
            ).reshape(-1)
        )

        targets.append(
            np.asarray(
                y_batch
            ).reshape(-1)
        )

    return (
        np.concatenate(predictions),
        np.concatenate(targets),
    )


def regression_metrics(
    target,
    prediction,
):
    target = np.asarray(
        target,
        dtype=np.float64,
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float64,
    )

    error = target - prediction

    mse = float(
        np.mean(error ** 2)
    )

    rmse = float(
        np.sqrt(mse)
    )

    ss_res = float(
        np.sum(error ** 2)
    )

    ss_tot = float(
        np.sum(
            (
                target
                - target.mean()
            ) ** 2
        )
    )

    if ss_tot < 1e-12:
        r2 = float("nan")
    else:
        r2 = float(
            1.0
            - ss_res / ss_tot
        )

    return {
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


# ============================================================
# ARTIFACTS
# ============================================================


def save_history(
    train_losses,
    val_losses,
    grad_norms,
):
    history = pd.DataFrame(
        {
            "epoch": np.arange(
                1,
                len(train_losses) + 1,
            ),
            "train_mse": train_losses,
            "val_mse": val_losses,
            "grad_norm_before_clip": grad_norms,
        }
    )

    history.to_csv(
        OUTPUT_DIR / "history.csv",
        index=False,
    )


def save_loss_plot(
    train_losses,
    val_losses,
):
    plt.figure(figsize=(9, 5))

    epochs = np.arange(
        1,
        len(train_losses) + 1,
    )

    plt.plot(
        epochs,
        train_losses,
        label="train",
    )

    plt.plot(
        epochs,
        val_losses,
        label="validation",
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("RNN / RMLP training")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "loss_curve.png",
        dpi=150,
    )

    plt.close()


def save_prediction_plot(
    target,
    prediction,
):
    count = min(
        500,
        len(target),
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        target[:count],
        label="actual",
    )

    plt.plot(
        prediction[:count],
        label="prediction",
    )

    plt.xlabel("Time step")
    plt.ylabel("Usage_kWh")
    plt.title(
        "RNN / RMLP: test prediction"
    )

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "test_predictions.png",
        dpi=150,
    )

    plt.close()


# ============================================================
# TRAIN
# ============================================================


def main():
    global DATA_PATH
    global OUTPUT_DIR
    global RECURRENT_TYPE
    global CONTEXT_LENGTH
    global HIDDEN_SIZE
    global EPOCHS
    global BATCH_SIZE
    global LEARNING_RATE
    global CONTRACT_KWH
    global USE_CONTRACT_FEATURES

    args = parse_args()
    DATA_PATH = args.data
    OUTPUT_DIR = args.output_dir
    RECURRENT_TYPE = args.recurrent_type
    CONTEXT_LENGTH = args.context_length
    HIDDEN_SIZE = args.hidden_size
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    LEARNING_RATE = args.lr
    CONTRACT_KWH = args.contract_kwh
    USE_CONTRACT_FEATURES = args.contract_features

    np.random.seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = load_data()

    (
        train_loader,
        val_loader,
        test_loader,
        target_mean,
        target_std,
    ) = build_dataloaders(frame)

    model = UsageModel(
        input_size=4 if USE_CONTRACT_FEATURES else 1,
        hidden_size=HIDDEN_SIZE,
        recurrent_type=RECURRENT_TYPE,
    )

    optimizer = Adam(
        lr=LEARNING_RATE,
        params=model.parameters(),
        weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    stale_epochs = 0

    train_losses = []
    val_losses = []
    grad_norms = []

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
        model.train()

        epoch_loss = 0.0
        epoch_samples = 0

        epoch_grad_norm = 0.0
        gradient_steps = 0

        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()

            x_tensor = Tensor(
                np.asarray(
                    x_batch,
                    dtype=np.float64,
                )
            )

            prediction = model(
                x_tensor
            )

            loss = mse_loss(
                prediction,
                y_batch,
            )

            loss.backward()

            norm_before_clip = (
                clip_grad_norm(
                    model.parameters(),
                    GRAD_CLIP,
                )
            )

            optimizer.step()

            batch_size = len(y_batch)

            epoch_loss += (
                float(loss.data)
                * batch_size
            )

            epoch_samples += batch_size

            epoch_grad_norm += (
                norm_before_clip
            )

            gradient_steps += 1

        train_mse = (
            epoch_loss
            / epoch_samples
        )

        val_mse = evaluate_loss(
            model,
            val_loader,
        )

        mean_grad_norm = (
            epoch_grad_norm
            / max(gradient_steps, 1)
        )

        train_losses.append(
            train_mse
        )

        val_losses.append(
            val_mse
        )

        grad_norms.append(
            mean_grad_norm
        )

        print(
            f"Epoch "
            f"{epoch:03d}/{EPOCHS} "
            f"| train_mse={train_mse:.6f} "
            f"| val_mse={val_mse:.6f} "
            f"| grad_norm_before_clip="
            f"{mean_grad_norm:.4f}"
        )

        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if (
            val_mse
            < best_val_loss - MIN_DELTA
        ):
            best_val_loss = val_mse
            best_epoch = epoch

            best_state = (
                snapshot_parameters(
                    model
                )
            )

            save_parameters(
                model,
                OUTPUT_DIR
                / "best_rnn.npz",
            )

            stale_epochs = 0

        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            print(
                f"Early stopping at epoch "
                f"{epoch}. "
                f"Best epoch: "
                f"{best_epoch}, "
                f"val_mse="
                f"{best_val_loss:.6f}"
            )

            break

    # ========================================================
    # RESTORE BEST MODEL
    # ========================================================

    if best_state is None:
        raise RuntimeError(
            "No best model state was saved"
        )

    restore_parameters(
        model,
        best_state,
    )

    # ========================================================
    # TEST
    # ========================================================

    normalized_prediction, normalized_target = predict(
        model,
        test_loader,
    )

    prediction = (
        normalized_prediction
        * target_std
        + target_mean
    )

    target = (
        normalized_target
        * target_std
        + target_mean
    )

    metrics = regression_metrics(
        target=target,
        prediction=prediction,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_history(
        train_losses=train_losses,
        val_losses=val_losses,
        grad_norms=grad_norms,
    )

    save_loss_plot(
        train_losses=train_losses,
        val_losses=val_losses,
    )

    save_prediction_plot(
        target=target,
        prediction=prediction,
    )

    pd.DataFrame(
        {
            "actual": target,
            "prediction": prediction,
        }
    ).to_csv(
        OUTPUT_DIR
        / "test_predictions.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
        )

    config = {
        "target": TARGET_COLUMN,
        "context_length": CONTEXT_LENGTH,
        "hidden_size": HIDDEN_SIZE,
        "recurrent_type": RECURRENT_TYPE,
        "use_contract_features": USE_CONTRACT_FEATURES,
        "contract_kwh": CONTRACT_KWH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "patience": PATIENCE,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "target_mean": target_mean,
        "target_std": target_std,
    }

    with open(
        OUTPUT_DIR / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Best val MSE: "
        f"{best_val_loss:.6f}"
    )

    print()
    print("Test metrics:")

    print(
        f"MSE : "
        f"{metrics['mse']:.6f}"
    )

    print(
        f"RMSE: "
        f"{metrics['rmse']:.6f}"
    )

    print(
        f"R^2 : "
        f"{metrics['r2']:.6f}"
    )

    print(
        f"Artifacts saved to: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
    
