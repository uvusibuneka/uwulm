import json

import hydra
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig, OmegaConf
from pathlib import Path

from .optimizers import SGD
from .autograd import CrossEntropyLoss, Tensor
from .metrics import Accuracy, Precision, Recall, F1Score, ROCCurve

from ..model.lab1 import Mushrooms
from ..data.dataset import MushroomLoader, MushroomsDataset
from ..data.onehot_encoding import OneHotEncoding

from sklearn.model_selection import train_test_split
import pandas as pd


def evaluate(model, dataloader, roc_path="./plots/lab1/roc_curve.png"):
    metrics = [
        Accuracy(),
        Precision(),
        Recall(),
        F1Score(),
        ROCCurve(),
    ]

    for x, targets in dataloader:
        logits = model.forward(Tensor(data=x))

        for metric in metrics:
            metric.update(logits, targets)

    for metric in metrics:
        if isinstance(metric, ROCCurve):
            metric.plot(roc_path)

    return {
        metric.__class__.__name__: metric.compute()
        for metric in metrics
        if not isinstance(metric, ROCCurve)
    }


def mean_loss(model, dataloader, loss_fn):
    total_loss = 0.0
    total_samples = 0
    for x, targets in dataloader:
        logits = model.forward(Tensor(data=x))
        loss = loss_fn.forward(logits=logits, target=targets)
        batch_size = len(targets)
        total_loss += float(loss.data) * batch_size
        total_samples += batch_size
    return total_loss / total_samples if total_samples else 0.0


def plot_loss_curves(train_losses, val_losses, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Mushroom Classification Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def save_parameters(model, output_path):
    arrays = {f"param_{i}": p.data for i, p in enumerate(model.parameters())}
    np.savez(output_path, **arrays)


def save_training_log(train_losses, val_losses, output_path):
    log = pd.DataFrame({
        "epoch": np.arange(1, len(train_losses) + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
    })
    log.to_csv(output_path, index=False)


def save_metrics(metrics, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    columns = [
        "class",
        "cap-shape",
        "cap-surface",
        "cap-color",
        "bruises",
        "odor",
        "gill-attachment",
        "gill-spacing",
        "gill-size",
        "gill-color",
        "stalk-shape",
        "stalk-root",
        "stalk-surface-above-ring",
        "stalk-surface-below-ring",
        "stalk-color-above-ring",
        "stalk-color-below-ring",
        "veil-type",
        "veil-color",
        "ring-number",
        "ring-type",
        "spore-print-color",
        "population",
        "habitat",
    ]

    data = pd.read_csv(
        "./data/raw/agaricus-lepiota.data",
        header=None,
        names=columns,
    )

    data["class"] = data["class"].map({
        "e": 0,
        "p": 1,
    })

    X_train, X_test, y_train, y_test = train_test_split(
        data.drop("class", axis=1),
        data["class"],
        random_state=42,
        test_size=0.3,
        stratify=data["class"],
    )

    dataset = MushroomsDataset(
        data=X_train,
        target=y_train,
    )

    test_dataset = MushroomsDataset(
        data=X_test,
        target=y_test,
    )

    batch_size = 32
    epochs = 50

    columns.remove("class")

    dataset = OneHotEncoding()(
        dataset,
        features=columns,
    )

    test_dataset = OneHotEncoding()(
        test_dataset,
        features=columns,
    )

    test_dataset.data = test_dataset.data.reindex(
        columns=dataset.data.columns,
        fill_value=False,
    )

    dataloader = MushroomLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    test_dataloader = MushroomLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = Mushrooms(
        d_model=256,
        in_features=dataset.data.shape[1],
    )

    optimizer = SGD(
        params=model.parameters(),
        lr=0.05,
    )

    loss_fn = CrossEntropyLoss()
    train_losses = []
    val_losses = []
    output_dir = Path("./plots/lab1")
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        epoch_loss = 0.0
        seen_samples = 0

        for x, targets in dataloader:
            optimizer.zero_grad()

            logits = model.forward(
                Tensor(data=x)
            )

            loss = loss_fn.forward(
                logits=logits,
                target=targets,
            )

            loss.backward()

            optimizer.step()

            batch_size_actual = len(targets)
            epoch_loss += float(loss.data) * batch_size_actual
            seen_samples += batch_size_actual

        train_losses.append(epoch_loss / seen_samples)
        val_losses.append(mean_loss(model, test_dataloader, loss_fn))

    plot_loss_curves(train_losses, val_losses, output_dir / "loss_curve.png")
    save_training_log(train_losses, val_losses, output_dir / "training_log.csv")
    save_parameters(model, output_dir / "mushroom_model.npz")

    test_metrics = evaluate(
        model=model,
        dataloader=test_dataloader,
        roc_path=output_dir / "roc_curve.png",
    )
    save_metrics(test_metrics, output_dir / "metrics.json")

    print("=== TEST ===")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
    
