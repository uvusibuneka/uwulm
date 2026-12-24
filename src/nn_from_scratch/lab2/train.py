import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

from ..core.autograd import CrossEntropyLoss, Tensor
from ..core.datasets import DataLoader
from ..core.metrics import MulticlassConfusionMatrix, MulticlassReport, MulticlassROC
from ..core.optimizers import SGD
from .data import MNISTDataset, load_mnist
from .model import MNISTModel


def parse_args():
    parser = argparse.ArgumentParser(description='Train a CNN classifier on MNIST.')
    parser.add_argument('--data-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--output-dir', type=Path, default=Path('plots'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--target-loss', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--tsne-max-points', type=int, default=3000)
    parser.add_argument('--tsne-perplexity', type=float, default=30.0)
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


def epoch_loss(model, dataloader, criterion, optimizer=None):
    total = 0.0
    for x, targets in dataloader:
        if optimizer is not None:
            optimizer.zero_grad()
        loss = criterion(model(Tensor(x)), targets)

        if optimizer is not None:
            loss.backward()
            optimizer.step()

        total += float(loss.data) * len(targets)

    return total / len(dataloader.dataset)


def evaluate(model, dataloader, output_dir):
    report = MulticlassReport()
    roc = MulticlassROC()
    predictions = []

    for x, targets in dataloader:
        logits = model(Tensor(x))
        report.update(logits, targets)
        roc.update(logits, targets)
        predictions.append(logits.data.argmax(axis=1))

    cm = MulticlassConfusionMatrix()
    cm.cm = report.cm.copy()
    cm.plot(output_dir / 'confusion_matrix.png')
    curve = roc.compute()

    fig, ax = plt.subplots(figsize=(7, 6))
    for c, (fpr, tpr, auc) in enumerate(zip(curve['fpr'], curve['tpr'], curve['auc_per_class'])):
        ax.plot(fpr, tpr, label=f'class {c} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set(
        xlabel='False Positive Rate',
        ylabel='True Positive Rate',
        title=f"ROC one-vs-rest (macro AUC={curve['auc_macro']:.4f})",
    )
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(output_dir / 'roc_curve.png', bbox_inches='tight')
    plt.close(fig)

    metrics = report.compute()
    metrics.update(
        auc_macro=curve['auc_macro'],
        auc_per_class=curve['auc_per_class'],
        confusion_matrix=cm.cm.tolist(),
    )

    return metrics, np.concatenate(predictions)


def tsne(x, perplexity):
    n = len(x)
    if perplexity >= n:
        perplexity = max(2.0, n / 3.0)
    squares = (x**2).sum(axis=1)
    distances = np.maximum(squares[:, None] + squares[None, :] - 2 * (x @ x.T), 0)
    probabilities = np.zeros((n, n))

    for i, row in enumerate(distances):
        mask = np.arange(n) != i
        d = row[mask]
        lower, upper, beta = 0.0, np.inf, 1.0

        for _ in range(50):
            p = np.exp(-d * beta)
            total = p.sum() or 1e-12
            entropy = np.log(total) + beta * np.sum(d * p) / total
            diff = entropy - np.log(perplexity)
            if abs(diff) < 1e-5:
                break
            if diff > 0:
                lower = beta
                beta = beta * 2 if np.isinf(upper) else (beta + upper) / 2
            else:
                upper = beta
                beta = (beta + lower) / 2

        probabilities[i, mask] = p / total

    p = np.maximum((probabilities + probabilities.T) / (2 * n), 1e-12)

    y = np.random.default_rng(42).normal(0, 1e-4, size=(n, 3))
    velocity = np.zeros_like(y)
    gains = np.ones_like(y)

    for iteration in range(1000):
        squares = (y**2).sum(axis=1)
        numer = 1 / (1 + squares[:, None] + squares[None, :] - 2 * (y @ y.T))
        np.fill_diagonal(numer, 0)
        q = np.maximum(numer / numer.sum(), 1e-12)
        pq = (p - q) * numer
        if iteration < 250:
            pq *= 12
        gradient = 4 * (pq.sum(axis=1, keepdims=True) * y - pq @ y)
        gains = np.maximum(
            np.where(np.sign(gradient) != np.sign(velocity), gains + 0.2, gains * 0.8), 0.01
        )
        velocity = 0.8 * velocity - 200 * gains * gradient
        y += velocity
        y -= y.mean(axis=0, keepdims=True)

    return y


def plot_tsne(images, labels, predictions, output_dir, max_points, perplexity):
    indices = np.arange(len(images))
    if len(images) > max_points:
        indices = np.random.default_rng(42).choice(len(images), max_points, replace=False)
    y = tsne(np.asarray(images, dtype=np.float64)[indices], perplexity)
    targets, preds = labels[indices], predictions[indices]
    errors = targets != preds

    fig = go.Figure()
    for digit in np.unique(targets):
        mask = targets == digit
        fig.add_trace(
            go.Scatter3d(
                x=y[mask, 0],
                y=y[mask, 1],
                z=y[mask, 2],
                mode='markers',
                marker={'size': 3, 'opacity': 0.6},
                name=f'digit {digit}',
                text=targets[mask],
                customdata=preds[mask],
                hovertemplate='true=%{text}<br>pred=%{customdata}<extra></extra>',
            )
        )

    if errors.any():
        fig.add_trace(
            go.Scatter3d(
                x=y[errors, 0],
                y=y[errors, 1],
                z=y[errors, 2],
                mode='markers',
                marker={'size': 4, 'color': 'black', 'symbol': 'x', 'opacity': 0.9},
                name='misclassified',
                text=[f'true={t}, pred={p}' for t, p in zip(targets[errors], preds[errors])],
                hovertemplate='%{text}<extra>misclassified</extra>',
            )
        )

    fig.update_layout(
        title='t-SNE 3D (MNIST input image embeddings)',
        scene=dict(xaxis_title='t-SNE 1', yaxis_title='t-SNE 2', zaxis_title='t-SNE 3'),
    )
    fig.write_html(output_dir / 'tsne_3d.html')
    print(f'Misclassified in t-SNE sample: {errors.sum()} of {len(errors)} ({errors.mean():.2%})')


def main():
    args = parse_args()
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_mnist(args.data_dir)
    y = data.pop('class')
    train_x, test_x, train_y, test_y = train_test_split(
        data.astype(float) / 255.0, y, random_state=args.seed, test_size=0.3, stratify=y
    )
    train = DataLoader(MNISTDataset(train_x, train_y), args.batch_size, shuffle=True)
    test = DataLoader(MNISTDataset(test_x, test_y), args.batch_size)

    model = MNISTModel()
    optimizer = SGD(lr=args.lr, params=model.parameters())
    criterion = CrossEntropyLoss()
    history = []
    no_improve = 0
    best_loss = prev_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss = epoch_loss(model, train, criterion, optimizer)
        val_loss = epoch_loss(model, test, criterion)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))

        if train_loss < best_loss:
            best_loss = train_loss
            best_state = [p.data.copy() for p in model.parameters()]

        no_improve = no_improve + 1 if train_loss >= prev_loss else 0
        prev_loss = train_loss
        if train_loss < args.target_loss or no_improve >= args.patience:
            break

    for p, values in zip(model.parameters(), best_state):
        p.data[...] = values
    output_dir = args.output_dir
    log = pd.DataFrame(history)
    log.to_csv(output_dir / 'training_log.csv', index=False)
    ax = log.plot(
        x='epoch',
        y=['train_loss', 'val_loss'],
        marker='o',
        figsize=(7, 5),
        grid=True,
        xlabel='Epoch',
        ylabel='Loss',
        title='CNN MNIST Loss',
    )
    ax.figure.savefig(output_dir / 'loss_curve.png', bbox_inches='tight')
    plt.close(ax.figure)
    np.savez(
        output_dir / 'mnist_cnn_model.npz',
        **{f'param_{i}': p.data for i, p in enumerate(model.parameters())},
    )
    results, predictions = evaluate(model, test, output_dir)
    (output_dir / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    cm = np.array(results['confusion_matrix'])
    np.fill_diagonal(cm, 0)
    mistakes = sorted(((cm[t, p], t, p) for t, p in zip(*cm.nonzero())), reverse=True)
    print(f'Misclassified in test: {cm.sum()} of {len(test_y)} ({cm.sum() / len(test_y):.2%})')
    for count, true, predicted in mistakes[:10]:
        print(f'{true} -> {predicted}: {count}')
    plot_tsne(
        test_x.to_numpy(),
        test_y.to_numpy(),
        predictions,
        output_dir,
        args.tsne_max_points,
        args.tsne_perplexity,
    )
    print(f'Artifacts saved to: {output_dir}')


if __name__ == '__main__':
    main()
