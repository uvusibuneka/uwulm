import argparse
import gc
import pickle
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    f1_score,
    roc_auc_score,
)

from ..core.autograd import CrossEntropyLoss, Tensor
from ..core.backend import get_array_module, set_array_backend, to_numpy
from ..core.optimizers import AdamW, Muon
from .data import encode, lexical_features, split_data
from .bpe import train_fast_bpe
from .model import ToxicTransformer


def evaluate(model, arrays, criterion, batch):
    xp = get_array_module()
    model.eval()
    x, features, labels = arrays
    losses, scores = [], []

    for i in range(0, len(x), batch):
        index = slice(i, i + batch)
        logits, _ = model(xp.asarray(x[index]), xp.asarray(features[index]))
        losses.append(float(criterion(logits, labels[index]).data) * len(labels[index]))

        data = to_numpy(logits.data)
        scores.extend(1 / (1 + np.exp(np.clip(data[:, 0] - data[:, 1], -50, 50))))

    return sum(losses) / len(labels), np.array(scores)


def threshold(y, p):
    grid = np.linspace(0.15, 0.85, 71)
    return float(max(grid, key=lambda t: f1_score(y, p >= t, average='macro')))


def save_results(path, frame, scores, cutoff, history):
    y = frame.label.to_numpy()
    predictions = (scores >= cutoff).astype(int)
    report = classification_report(y, predictions, output_dict=True, zero_division=0)

    metrics = {
        'test_macro_f1': report['macro avg']['f1-score'],
        'test_accuracy': report['accuracy'],
        'test_auc': roc_auc_score(y, scores),
        'threshold': cutoff,
    }

    for label in ('0', '1'):
        metrics.update(
            {
                f'test_class_{label}_{key}': report[label][key]
                for key in ('precision', 'recall', 'f1-score', 'support')
            }
        )

    pd.DataFrame(history).to_csv(path / 'history.csv', index=False)
    (path / 'training.log').write_text(
        '\n'.join(f'{epoch + 1} {row}' for epoch, row in enumerate(history))
    )
    pd.DataFrame(
        {'text': frame.text, 'label': y, 'prediction': predictions, 'score': scores}
    ).to_csv(path / 'predictions.csv', index=False)
    (path / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    for key in ('train_loss', 'val_loss', 'val_macro_f1'):
        plt.plot([item[key] for item in history], label=key)
    plt.legend()
    plt.savefig(path / 'training.png')
    plt.close()
    ConfusionMatrixDisplay.from_predictions(y, predictions).figure_.savefig(
        path / 'confusion_matrix.png'
    )
    plt.close()
    RocCurveDisplay.from_predictions(y, scores).figure_.savefig(path / 'roc.png')
    plt.close()

    return metrics


def train_epoch(model, data, criterion, muon, adam, batch_size, rng):
    xp = get_array_module()
    x, features, labels = data
    model.train()
    losses, objectives = [], []
    batches = np.array_split(rng.permutation(len(labels)), int(np.ceil(len(labels) / batch_size)))

    for index in batches:
        model.zero_grad()
        logits, balance = model(xp.asarray(x[index]), xp.asarray(features[index]))
        classification_loss = criterion(logits, labels[index])
        loss = classification_loss + Tensor(0.01) * balance

        loss.backward()
        muon.step()
        adam.step()

        losses.append(float(classification_loss.data) * len(index))
        objectives.append(float(loss.data) * len(index))

    return sum(losses) / len(labels), sum(objectives) / len(labels)


def fit(args, frames, features, size):
    xp = get_array_module()
    xp.random.seed(42)
    rng = np.random.default_rng(42)
    path = args.output_dir / f'{size}-moe'
    path.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=f'{path.name}-lr-half'):
        bpe = train_fast_bpe('\n'.join(frames[0].text), vocab_size=size, special_tokens=())
        bpe.save(path / 'bpe.json')
        arrays = []

        for part, frame, lexical in zip(('train', 'val', 'test'), frames, features):
            tokens, mean, truncated = encode(bpe, frame, args.max_length)
            arrays.append((tokens, lexical, frame.label.to_numpy()))
            mlflow.log_metrics(
                {f'{part}_mean_tokens': float(mean), f'{part}_truncated': float(truncated)}
            )

        model = ToxicTransformer(bpe.actual_vocab_size + 1, args.width, features[0].shape[1])
        params = model.parameters()
        muon_params = model.muon_parameters()
        muon_lr, adam_lr = 0.0025, 0.0005
        muon = Muon(muon_params, lr=muon_lr)
        adam = AdamW(adam_lr, [p for p in params if all(p is not m for m in muon_params)])
        criterion = CrossEntropyLoss(label_smoothing=0.02)

        mlflow.log_params(
            vars(args)
            | {
                'vocab_size': size,
                'actual_vocab_size': len(bpe.vocab),
                'moe': True,
                'muon_lr': muon_lr,
                'adam_lr': adam_lr,
                'parameters': sum(p.data.size for p in params),
            }
        )

        history, best, best_state, cutoff = [], -1, None, 0.5
        for epoch in range(args.epochs):
            factor = min((epoch + 1) / 2, 1) * (
                0.1 + 0.9 * (1 + np.cos(np.pi * epoch / args.epochs)) / 2
            )
            muon.lr, adam.lr = muon_lr * factor, adam_lr * factor

            train_loss, objective = train_epoch(
                model, arrays[0], criterion, muon, adam, args.batch_size, rng
            )

            val_loss, val_scores = evaluate(model, arrays[1], criterion, args.batch_size)
            candidate = threshold(arrays[1][2], val_scores)
            f1 = f1_score(arrays[1][2], val_scores >= candidate, average='macro')

            row = {
                'train_loss': train_loss,
                'train_objective': objective,
                'val_loss': val_loss,
                'val_macro_f1': f1,
                'muon_lr': muon.lr,
                'adam_lr': adam.lr,
            }
            history.append(row)
            mlflow.log_metrics(row, step=epoch)
            print(path.name, epoch + 1, row, flush=True)

            if f1 > best:
                best, cutoff = f1, candidate
                best_state = [to_numpy(p.data).copy() for p in params]

            gc.collect()

        for parameter, value in zip(params, best_state):
            parameter.data[...] = xp.asarray(value)

        np.savez_compressed(path / 'weights.npz', *best_state)

        _, scores = evaluate(model, arrays[2], criterion, args.batch_size)

        metrics = save_results(path, frames[2], scores, cutoff, history)
        mlflow.log_metrics(metrics | {'best_val_macro_f1': best})

        mlflow.log_artifact(str(args.output_dir / "lexical.pkl"))
        mlflow.log_artifact(str(args.output_dir / "splits.csv"))
        (path / "config.json").write_text(
            json.dumps(
                {
                    "width": args.width,
                    "moe": True,
                    "max_length": args.max_length,
                    "vocab_size": bpe.actual_vocab_size + 1,
                    "lexical_analyzer": "char",
                    "lexical_ngram_range": [3, 5],
                    "lexical_folds": 5,
                    "split_seed": 42,
                    "muon_lr": muon_lr,
                    "adam_lr": adam_lr,
                },
                indent=2,
            )
        )
        mlflow.log_artifacts(str(path))

        return best, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data', type=Path, default=Path('data/raw/russian_comments_from_2ch_pikabu.csv')
    )
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/lab5'))
    parser.add_argument('--vocab-size', type=int, default=4096)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=48)
    parser.add_argument('--array-backend', default='cupy')
    args = parser.parse_args()

    set_array_backend(args.array_backend)
    frames = split_data(args.data)
    features, lexical = lexical_features(*frames)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_ids = pd.concat(
        [
            pd.DataFrame(
                {
                    'split': name,
                    'label': frame.label,
                    'text_sha256': frame.text.map(
                        lambda text: hashlib.sha256(text.encode()).hexdigest()
                    ),
                }
            )
            for name, frame in zip(('train', 'validation', 'test'), frames)
        ]
    )
    split_ids.to_csv(args.output_dir / 'splits.csv', index=False)
    with open(args.output_dir / 'lexical.pkl', 'wb') as file:
        pickle.dump(lexical, file)
    mlflow.set_experiment('lab5-toxic-transformer')
    fit(args, frames, features, args.vocab_size)


if __name__ == '__main__':
    main()
