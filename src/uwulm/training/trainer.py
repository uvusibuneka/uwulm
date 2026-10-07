import argparse
import gzip
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plotly.graph_objects as go

from .optimizers import SGD
from .autograd import CrossEntropyLoss, Tensor
from .metrics import (
    MulticlassConfusionMatrix,
    MulticlassReport,
    MulticlassROC,
)

from ..model.lab2 import MNISTModel
from ..data.dataset import DataLoader, TabularDataset

from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN classifier on MNIST.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--target-loss", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    parser.add_argument("--tsne-max-points", type=int, default=3000)
    parser.add_argument("--tsne-perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_idx(path, offset):
    return np.frombuffer(gzip.open(path, "rb").read(), dtype=np.uint8, offset=offset)


def load_mnist(path="./data/raw"):
    X = np.concatenate([
        read_idx(f"{path}/train-images-idx3-ubyte.gz", 16).reshape(-1, 784),
        read_idx(f"{path}/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784),
    ])

    y = np.concatenate([
        read_idx(f"{path}/train-labels-idx1-ubyte.gz", 8),
        read_idx(f"{path}/t10k-labels-idx1-ubyte.gz", 8),
    ])

    data = pd.DataFrame(X)
    data["class"] = y
    return data

def evaluate(model, dataloader, n_classes=10):
    cm_metric = MulticlassConfusionMatrix(n_classes=n_classes)
    report_metric = MulticlassReport(n_classes=n_classes)
    roc_metric = MulticlassROC(n_classes=n_classes)

    for x, targets in dataloader:
        logits = model.forward(Tensor(data=x))
        cm_metric.update(logits, targets)
        report_metric.update(logits, targets)
        roc_metric.update(logits, targets)

    report = report_metric.compute()
    return {
        "accuracy": report["accuracy"],
        "precision_macro": report["precision_macro"],
        "recall_macro": report["recall_macro"],
        "f1_macro": report["f1_macro"],
        "precision_weighted": report["precision_weighted"],
        "recall_weighted": report["recall_weighted"],
        "f1_weighted": report["f1_weighted"],
        "per_class_f1": report["per_class_f1"],
        "confusion_matrix": cm_metric.cm.copy(),
        "roc": roc_metric.compute(),
        "_cm_metric": cm_metric,
        "_report_metric": report_metric,
        "_roc_metric": roc_metric,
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
    plt.title("CNN MNIST Loss")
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
    payload = {
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
        "auc_macro": metrics["roc"]["auc_macro"],
        "per_class_f1": metrics["per_class_f1"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _pairwise_distances(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X ** 2, axis=1)
    dist = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.maximum(dist, 0.0, out=dist)
    return dist


def _hbeta(D_row: np.ndarray, beta: float):
    finite_mask = np.isfinite(D_row)
    distances = D_row[finite_mask]
    P_finite = np.exp(-distances * beta)
    P = np.zeros_like(D_row, dtype=np.float64)
    P_sum = np.sum(P_finite)
    if P_sum == 0.0:
        P_sum = 1e-12
    H = np.log(P_sum) + beta * np.sum(distances * P_finite) / P_sum
    P[finite_mask] = P_finite / P_sum
    return H, P


def _binary_search_perplexity(distances, perplexity, tol=1e-5, max_iter=50):
    n = distances.shape[0]
    target = np.log(perplexity)
    P = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        beta_min, beta_max = -np.inf, np.inf
        beta = 1.0
        D_row = distances[i].copy()
        D_row[i] = np.inf

        for _ in range(max_iter):
            H, this_P = _hbeta(D_row, beta)
            diff = H - target
            if abs(diff) < tol:
                break
            if diff > 0:
                beta_min = beta
                beta = beta * 2.0 if np.isinf(beta_max) else 0.5 * (beta + beta_max)
            else:
                beta_max = beta
                beta = beta * 0.5 if np.isinf(beta_min) else 0.5 * (beta + beta_min)

        P[i] = this_P
    return P


def tsne(
    X,
    n_components=3,
    perplexity=30.0,
    learning_rate=200.0,
    n_iter=1000,
    early_exaggeration=12.0,
    early_exaggeration_iter=250,
    momentum=0.8,
    final_momentum=0.8,
    min_gain=0.01,
    seed=42,
):
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    if perplexity >= n:
        perplexity = max(2.0, n / 3.0)

    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    distances = _pairwise_distances(X)
    P = _binary_search_perplexity(distances, perplexity)
    P = (P + P.T) / (2.0 * n)
    np.maximum(P, 1e-12, out=P)

    Y = rng.normal(0.0, 1e-4, size=(n, n_components))
    iY = np.zeros_like(Y)
    gains = np.ones_like(Y)

    for it in range(n_iter):
        sum_Y = np.sum(Y ** 2, axis=1)
        num = 1.0 / (1.0 + sum_Y[:, None] + sum_Y[None, :] - 2.0 * (Y @ Y.T))
        np.fill_diagonal(num, 0.0)
        Q = num / np.sum(num)
        np.maximum(Q, 1e-12, out=Q)

        PQ = (P - Q) * num
        if it < early_exaggeration_iter:
            PQ = PQ * early_exaggeration

        dY = 4.0 * (np.sum(PQ, axis=1, keepdims=True) * Y - PQ @ Y)

        gains = np.where(np.sign(dY) != np.sign(iY), gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, min_gain)

        mom = momentum if it < early_exaggeration_iter else final_momentum
        iY = mom * iY - learning_rate * gains * dY
        Y = Y + iY
        Y = Y - Y.mean(axis=0, keepdims=True)

    return Y

def plot_tsne_3d(embeddings, labels, output_path, perplexity=30.0,
                 max_points=3000, errors_mask=None, predictions=None,
                 title="t-SNE 3D (MNIST input image embeddings)"):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    predictions = None if predictions is None else np.asarray(predictions)

    if len(embeddings) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(embeddings), size=max_points, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]
        if errors_mask is not None:
            errors_mask = np.asarray(errors_mask)[idx]
        if predictions is not None:
            predictions = predictions[idx]

    Y = tsne(embeddings, n_components=3, perplexity=perplexity)

    fig = go.Figure()
    for cls in np.unique(labels):
        mask = labels == cls
        customdata = None
        hovertemplate = "true=%{text}<extra></extra>"
        if predictions is not None:
            customdata = predictions[mask]
            hovertemplate = "true=%{text}<br>pred=%{customdata}<extra></extra>"

        fig.add_trace(
            go.Scatter3d(
                x=Y[mask, 0], y=Y[mask, 1], z=Y[mask, 2],
                mode="markers",
                marker=dict(size=3, opacity=0.6),
                name=f"digit {int(cls)}",
                text=labels[mask],
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    if errors_mask is not None and errors_mask.any():
        error_text = [f"true={t}, pred={p}" for t, p in zip(labels[errors_mask], predictions[errors_mask])] if predictions is not None else None
        fig.add_trace(
            go.Scatter3d(
                x=Y[errors_mask, 0], y=Y[errors_mask, 1], z=Y[errors_mask, 2],
                mode="markers",
                marker=dict(size=4, color="black", symbol="x", opacity=0.9),
                name="misclassified",
                text=error_text,
                hovertemplate="%{text}<extra>misclassified</extra>" if error_text is not None else None,
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="t-SNE 1",
            yaxis_title="t-SNE 2",
            zaxis_title="t-SNE 3",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    fig.write_html(output_path)
    return fig

def extract_input_embeddings_and_predictions(model, dataloader):
    embeddings = []
    labels = []
    predictions = []

    for x, targets in dataloader:
        t = Tensor(data=x)
        logits = model.forward(t)

        embeddings.append(np.asarray(x, dtype=np.float64).reshape(len(x), -1))
        labels.append(np.asarray(targets))
        predictions.append(logits.data.argmax(axis=1))

    return (
        np.concatenate(embeddings, axis=0),
        np.concatenate(labels, axis=0),
        np.concatenate(predictions, axis=0),
    )


def summarize_tsne_errors(labels, predictions, n_classes=10, top_k=10):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    errors_mask = labels != predictions
    errors_count = int(errors_mask.sum())
    total = int(len(labels))

    pairs = []
    for true_cls in range(n_classes):
        for pred_cls in range(n_classes):
            if true_cls == pred_cls:
                continue
            count = int(np.sum((labels == true_cls) & (predictions == pred_cls)))
            if count:
                pairs.append((count, true_cls, pred_cls))
    pairs.sort(reverse=True)

    print(f"Ошибок на t-SNE выборке: {errors_count} из {total} ({errors_count / total:.2%})")
    print("Самые частые ошибки true -> pred:")
    for count, true_cls, pred_cls in pairs[:top_k]:
        print(f"  {true_cls} -> {pred_cls}: {count}")
    if not pairs:
        print("  ошибок нет")


def run_post_train_tsne(model, dataloader, output_dir, perplexity, max_points):
    embeddings, tsne_labels, tsne_preds = extract_input_embeddings_and_predictions(
        model,
        dataloader,
    )
    errors_mask = tsne_labels != tsne_preds
    print(f"Input image embeddings: {embeddings.shape}")
    summarize_tsne_errors(tsne_labels, tsne_preds, n_classes=10)

    plot_tsne_3d(
        embeddings=embeddings,
        labels=tsne_labels,
        output_path=output_dir / "tsne_3d.html",
        perplexity=perplexity,
        max_points=max_points,
        errors_mask=errors_mask,
        predictions=tsne_preds,
        title="t-SNE 3D (MNIST input image embeddings)",
    )



def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    data = load_mnist(args.data_dir)

    X = data.drop("class", axis=1).astype(float) / 255.0
    y = data["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=args.seed, test_size=0.3, stratify=y
    )

    dataset = TabularDataset(data=X_train, target=y_train)
    test_dataset = TabularDataset(data=X_test, target=y_test)

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = MNISTModel()

    optimizer = SGD(params=model.parameters(), lr=args.lr)
    loss_fn = CrossEntropyLoss()

    no_improve = 0
    prev_loss = float("inf")
    best_loss = float("inf")
    best_state = None
    train_losses = []
    val_losses = []

    for _ in range(args.epochs):
        epoch_loss = 0.0
        seen_samples = 0
        for x, targets in dataloader:
            optimizer.zero_grad()
            logits = model.forward(Tensor(data=x))
            loss = loss_fn.forward(logits=logits, target=targets)
            loss.backward()
            optimizer.step()
            batch_size_actual = len(targets)
            epoch_loss += float(loss.data) * batch_size_actual
            seen_samples += batch_size_actual

        avg_loss = epoch_loss / seen_samples
        val_loss = mean_loss(model, test_dataloader, loss_fn)
        train_losses.append(avg_loss)
        val_losses.append(val_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = [p.data.copy() for p in model.parameters()]

        if avg_loss < args.target_loss:
            break

        if avg_loss >= prev_loss:
            no_improve += 1
        else:
            no_improve = 0
        prev_loss = avg_loss

        if no_improve >= args.patience:
            break

    plot_loss_curves(train_losses, val_losses, args.output_dir / "loss_curve.png")
    save_training_log(train_losses, val_losses, args.output_dir / "training_log.csv")

    if best_state is not None:
        for p, v in zip(model.parameters(), best_state):
            p.data[...] = v
    save_parameters(model, args.output_dir / "mnist_cnn_model.npz")

    results = evaluate(model=model, dataloader=test_dataloader, n_classes=10)
    save_metrics(results, args.output_dir / "metrics.json")

    print(f"Accuracy:           {results['accuracy']:.4f}")
    print(f"Precision (macro):  {results['precision_macro']:.4f}")
    print(f"Recall (macro):     {results['recall_macro']:.4f}")
    print(f"F1 (macro):         {results['f1_macro']:.4f}")
    print(f"Precision (weighted): {results['precision_weighted']:.4f}")
    print(f"Recall (weighted):    {results['recall_weighted']:.4f}")
    print(f"F1 (weighted):        {results['f1_weighted']:.4f}")
    print(f"AUC (macro):        {results['roc']['auc_macro']:.4f}")

    print("\nPer-class F1:")
    for c, f1 in enumerate(results["per_class_f1"]):
        print(f"  digit {c}: {f1:.4f}")

    print("\nConfusion matrix:")
    print(results["confusion_matrix"])

    results["_cm_metric"].plot(args.output_dir / "confusion_matrix.png")
    results["_roc_metric"].plot(args.output_dir / "roc_curve.png")

    print("\n=== t-SNE ===")
    run_post_train_tsne(
        model=model,
        dataloader=test_dataloader,
        output_dir=args.output_dir,
        perplexity=args.tsne_perplexity,
        max_points=args.tsne_max_points,
    )
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
