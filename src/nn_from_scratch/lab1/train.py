import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from ..core.autograd import CrossEntropyLoss, Tensor
from ..core.datasets import DataLoader
from ..core.metrics import Accuracy, F1Score, Precision, Recall, ROCCurve
from ..core.optimizers import SGD
from .data import MushroomDataset
from .model import Mushrooms
from .onehot import OneHotEncoding


def evaluate(model, dataloader, output_dir):
    metrics = [Accuracy(), Precision(), Recall(), F1Score()]
    roc = ROCCurve()

    for x, targets in dataloader:
        logits = model(Tensor(x))
        for metric in [*metrics, roc]:
            metric.update(logits, targets)

    roc.plot(output_dir / 'roc_curve.png')
    return {type(metric).__name__: metric.compute() for metric in metrics}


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


@hydra.main(version_base=None, config_path='configs', config_name='config')
def main(cfg: DictConfig):
    columns = (
        'class cap-shape cap-surface cap-color bruises odor gill-attachment '
        'gill-spacing gill-size gill-color stalk-shape stalk-root '
        'stalk-surface-above-ring stalk-surface-below-ring stalk-color-above-ring '
        'stalk-color-below-ring veil-type veil-color ring-number ring-type '
        'spore-print-color population habitat'
    ).split()

    data = pd.read_csv('data/raw/agaricus-lepiota.data', header=None, names=columns)
    y = data.pop('class').map({'e': 0, 'p': 1})
    train_x, test_x, train_y, test_y = train_test_split(
        data, y, random_state=42, test_size=0.3, stratify=y
    )

    encode = OneHotEncoding()
    train = encode(MushroomDataset(train_x, train_y), features=columns[1:])
    test = encode(MushroomDataset(test_x, test_y), features=columns[1:])
    test.data = test.data.reindex(columns=train.data.columns, fill_value=False)

    train_loader = DataLoader(train, batch_size=32, shuffle=True)
    test_loader = DataLoader(test, batch_size=32)

    model = Mushrooms(d_model=cfg.model.d_model, in_features=train.data.shape[1])
    optimizer = SGD(params=model.parameters(), lr=0.05)
    criterion = CrossEntropyLoss()

    history = []

    for epoch in range(1, 51):
        train_loss = epoch_loss(model, train_loader, criterion, optimizer)
        val_loss = epoch_loss(model, test_loader, criterion)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))

    output_dir = Path('plots/lab1')
    output_dir.mkdir(parents=True, exist_ok=True)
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
        title='Mushroom Classification Loss',
    )
    ax.figure.savefig(output_dir / 'loss_curve.png', bbox_inches='tight')
    plt.close(ax.figure)

    np.savez(
        output_dir / 'mushroom_model.npz',
        **{f'param_{i}': p.data for i, p in enumerate(model.parameters())},
    )

    metrics = evaluate(model, test_loader, output_dir)
    (output_dir / 'metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    for name, value in metrics.items():
        print(f'{name}: {value:.4f}')


if __name__ == '__main__':
    main()
