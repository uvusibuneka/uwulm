import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from nn_from_scratch.core.autograd import CrossEntropyLoss, Tensor
from nn_from_scratch.core.backend import (
    backend_name,
    free_gpu_memory,
    get_array_module,
    set_array_backend,
    to_numpy,
)
from nn_from_scratch.core.layers import Linear
from nn_from_scratch.core.optimizers import AdamW
from nn_from_scratch.lab5.data import (
    FEATURE_DIM,
    LABEL_COLUMNS,
    NB_DIM,
    TEXT_COLUMNS,
    TFIDF_DIM,
    ToxicCommentsDataset,
    Vocabulary,
    build_idf_table,
    build_nb_table,
    deduplicate_toxic_comments,
    load_toxic_comments,
    preprocess_toxic_comments,
)
from nn_from_scratch.lab5.model import ToxicTransformer
from nn_from_scratch.lab5.nn import GELU, Sequential

DEFAULT_DATA_DIR = Path("data/raw")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Transformer classifier for Russian toxic comments."
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--deduplicate", choices=("none", "max", "drop"), default="max")
    parser.add_argument("--vectorizer", choices=("word", "char-ngram"), default="word")
    parser.add_argument("--clean-text", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--punctuation-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--normalize-obfuscated", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--text-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tfidf-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--nb-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--word-dropout", type=float, default=0.0)
    parser.add_argument("--random-crop-prob", type=float, default=0.0)
    parser.add_argument("--min-crop-ratio", type=float, default=0.75)
    parser.add_argument("--char-noise", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--lr-decay", type=float, default=0.85)
    parser.add_argument("--scheduler", choices=("decay", "cosine", "pulse"), default="cosine")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--pulse-after", type=int, default=3)
    parser.add_argument("--pulse-factor", type=float, default=2.5)
    parser.add_argument("--pulse-cooldown", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--pooling", choices=("mean", "max", "cls", "attn", "meanmax"), default="meanmax")
    parser.add_argument("--jk", choices=("none", "concat"), default="concat")
    parser.add_argument("--attention-mode", choices=("standard", "bidirectional"), default="standard")
    parser.add_argument("--mlp-pretrain-epochs", type=int, default=0)
    parser.add_argument("--mlp-pretrain-task", choices=("masked-word", "next-word", "sampled-word"), default="masked-word")
    parser.add_argument("--mlp-pretrain-lr", type=float, default=5e-4)
    parser.add_argument("--mlp-pretrain-weight-decay", type=float, default=0.01)
    parser.add_argument("--mlp-pretrain-hidden", type=int, default=64)
    parser.add_argument("--loss", choices=("ce", "weighted-ce", "focal"), default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.0)
    parser.add_argument("--contrastive-margin", type=float, default=1.0)
    parser.add_argument(
        "--oversample-minority",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--hard-example-mining",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--hard-example-factor", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab5"))
    parser.add_argument("--init-model-path", type=Path, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--threshold-grid-size", type=int, default=181)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--disable-early-stopping", action="store_true")
    parser.add_argument(
        "--build-loss-landscape",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--landscape-samples", type=int, default=512)
    parser.add_argument("--landscape-grid-size", type=int, default=11)
    parser.add_argument("--landscape-radius", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--array-backend", choices=("auto", "numpy", "cupy"), default="auto")
    parser.add_argument("--gpu-mem-limit-gb", type=float, default=None,
                        help="Cap the CuPy memory pool (no limit by default).")
    return parser.parse_args()


def find_dataset_file(path: Path) -> Path:
    if path.exists():
        return path

    candidates = [
        candidate
        for candidate in sorted(DEFAULT_DATA_DIR.glob("*.csv"))
        if looks_like_toxic_comments_csv(candidate)
    ]
    if len(candidates) == 1:
        print(f"Dataset was not found at {path}; using {candidates[0]} instead.")
        return candidates[0]

    if candidates:
        names = "\n".join(f"  - {candidate}" for candidate in candidates)
        raise FileNotFoundError(
            f"Dataset was not found at {path}.\n"
            f"Found several CSV files in {DEFAULT_DATA_DIR}, choose one with --data:\n{names}"
        )

    raise FileNotFoundError(
        f"Dataset was not found at {path}.\n"
        "Download and unzip the Kaggle dataset:\n"
        "  https://www.kaggle.com/datasets/aybatov/toxic-russian-comments-from-pikabu-and-2ch\n"
        "Then run, for example:\n"
        "  PYTHONPATH=src .venv/bin/python -m nn_from_scratch.lab5.train "
        "--data data/raw/<csv-file-name>.csv"
    )


def looks_like_toxic_comments_csv(path: Path) -> bool:
    try:
        columns = set(pd.read_csv(path, nrows=0).columns)
    except (OSError, ValueError):
        return False

    lowered = {column.lower() for column in columns}
    has_text = any(column in columns or column.lower() in lowered for column in TEXT_COLUMNS)
    has_label = any(column in columns or column.lower() in lowered for column in LABEL_COLUMNS)
    return has_text and has_label


class WeightedFocalLoss:
    def __init__(self, class_weights=None, gamma=0.0):
        self.class_weights = class_weights
        self.gamma = gamma
        self.result = None

    def forward(self, logits: Tensor, target: np.ndarray) -> Tensor:
        xp = get_array_module()
        target = xp.asarray(target, dtype=int)
        if logits.data.ndim == 1:
            logits = logits.reshape(1, logits.data.shape[0])
            target = xp.asarray([target], dtype=int)

        rows = xp.arange(logits.data.shape[0])
        max_logits = logits.max(axis=1, keepdims=True)
        shifted = logits - max_logits
        correct_logits = shifted[(rows, target)]
        log_sum_exp = shifted.exp().sum(axis=1).log()
        ce = -correct_logits + log_sum_exp

        loss = ce
        if self.class_weights is not None:
            loss = loss * Tensor(self.class_weights[to_numpy(target)])
        if self.gamma > 0.0:
            pt = (-ce).exp()
            loss = loss * ((Tensor(1.0) - pt) ** self.gamma)

        self.result = loss.mean()
        return self.result

    def __call__(self, logits, target):
        return self.forward(logits, target)


def balanced_class_weights(labels):
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2).astype(float)
    total = counts.sum()
    weights = total / (len(counts) * np.maximum(counts, 1.0))
    return weights / weights.mean()


def make_epoch_indices(
    dataset,
    shuffle=False,
    oversample_minority=False,
    hard_indices=None,
    hard_example_factor=1,
):
    indices = np.arange(len(dataset))
    if oversample_minority:
        labels = np.asarray(dataset.labels, dtype=int)
        class_indices = [indices[labels == cls] for cls in np.unique(labels)]
        max_count = max(len(cls_indices) for cls_indices in class_indices)
        indices = np.concatenate([
            np.random.choice(cls_indices, size=max_count, replace=len(cls_indices) < max_count)
            for cls_indices in class_indices
        ])
    if hard_indices is not None and len(hard_indices) > 0 and hard_example_factor > 1:
        hard_indices = np.asarray(hard_indices, dtype=int)
        indices = np.concatenate([indices] + [hard_indices] * (hard_example_factor - 1))
    if shuffle:
        np.random.shuffle(indices)
    return indices


def iterate_batches(
    dataset,
    batch_size,
    shuffle=False,
    oversample_minority=False,
    hard_indices=None,
    hard_example_factor=1,
):
    indices = make_epoch_indices(
        dataset,
        shuffle=shuffle,
        oversample_minority=oversample_minority,
        hard_indices=hard_indices,
        hard_example_factor=hard_example_factor,
    )

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        items = [dataset[int(i)] for i in batch_indices]
        batch = {
            "input_ids": np.stack([item["input_ids"] for item in items]),
            "label": np.array([item["label"] for item in items], dtype=int),
        }
        if "text_features" in items[0]:
            batch["text_features"] = np.stack([item["text_features"] for item in items])
        yield batch


def softmax_numpy(logits):
    logits = to_numpy(logits)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def predictions_from_scores(scores, threshold=0.5):
    return (np.asarray(scores) >= threshold).astype(int)


def classification_metrics(labels, predictions, scores):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    scores = np.asarray(scores, dtype=float)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "auc": roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else float("nan"),
    }


def best_f1_threshold(labels, scores, grid_size=101):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    thresholds = np.linspace(0.05, 0.95, grid_size)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        score = f1_score(labels, predictions_from_scores(scores, threshold), zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def evaluate(model, dataset, batch_size, criterion=None, threshold=0.5):
    model.eval()
    all_labels = []
    all_predictions = []
    all_scores = []
    losses = []

    for batch in iterate_batches(dataset, batch_size, shuffle=False):
        input_ids = batch["input_ids"]
        text_features = batch.get("text_features")
        labels = batch["label"]
        logits = model(input_ids, text_features)
        if criterion is not None:
            losses.append(float(criterion(logits, labels).data))
        probabilities = softmax_numpy(logits.data)[:, 1]
        predictions = predictions_from_scores(probabilities, threshold)

        all_labels.extend(labels.tolist())
        all_predictions.extend(predictions.tolist())
        all_scores.extend(probabilities.tolist())
        del input_ids, labels, logits, probabilities, predictions

    if criterion is not None:
        criterion.result = None
    gc.collect()

    labels_arr = np.array(all_labels)
    preds_arr = np.array(all_predictions)
    scores_arr = np.array(all_scores)

    metrics = classification_metrics(labels_arr, preds_arr, scores_arr)
    if losses:
        metrics["loss"] = float(np.mean(losses))
    return metrics, labels_arr, preds_arr, scores_arr


def find_misclassified_indices(model, dataset, batch_size):
    model.eval()
    hard_indices = []
    offset = 0
    for batch in iterate_batches(dataset, batch_size, shuffle=False):
        input_ids = batch["input_ids"]
        text_features = batch.get("text_features")
        labels = batch["label"]
        logits = model(input_ids, text_features)
        predictions = to_numpy(logits.data.argmax(axis=1))
        missed = np.flatnonzero(predictions != labels)
        hard_indices.extend((offset + missed).tolist())
        offset += len(labels)
        del input_ids, labels, logits, predictions, batch
    gc.collect()
    return np.asarray(hard_indices, dtype=int)


def make_loss(args, train_labels):
    if args.loss == "ce":
        return CrossEntropyLoss()

    class_weights = balanced_class_weights(train_labels)
    if args.loss == "weighted-ce":
        return WeightedFocalLoss(class_weights=class_weights, gamma=0.0)
    return WeightedFocalLoss(class_weights=class_weights, gamma=args.focal_gamma)


def supervised_centroid_contrastive_loss(embeddings: Tensor, labels, margin=1.0) -> Tensor:
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        return Tensor(0.0)

    losses = []
    centroids = []
    for cls in (0, 1):
        mask = (labels == cls).astype(float)[:, None]
        count = float(mask.sum())
        if count <= 0:
            return Tensor(0.0)
        mask_t = Tensor(mask)
        centroid = (embeddings * mask_t).sum(axis=0, keepdims=True) / Tensor(count)
        centroids.append(centroid)
        compactness = (((embeddings - centroid) ** 2).sum(axis=1, keepdims=True) * mask_t).sum() / Tensor(count)
        losses.append(compactness)

    distance = ((centroids[0] - centroids[1]) ** 2).sum()
    separation = Tensor(max(0.0, margin - float(distance.data)))
    return losses[0] + losses[1] + separation


def save_loss_curves(train_losses, val_losses, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Transformer Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(output_dir / "loss_curve.png", bbox_inches="tight")
    plt.close()


def save_evaluation_plots(labels, predictions, scores, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label="Transformer")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(output_dir / "roc_curve.png", bbox_inches="tight")
    plt.close()

    display = ConfusionMatrixDisplay.from_predictions(labels, predictions)
    display.figure_.savefig(output_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(display.figure_)


def snapshot_parameters(model):
    return [to_numpy(p.data).copy() for p in model.parameters()]


def _install_graceful_shutdown(model, output_dir):
    """On SIGTERM/SIGINT save weights, free the GPU pool and exit.

    Lets an operator stop training with plain `kill <pid>` without
    leaking GPU memory or losing the current weights. Resume with
    `--init-model-path <output_dir>/interrupted.npz`.
    """
    import signal as _signal

    def _handler(signum, _frame):
        try:
            save_parameters(model, output_dir / "interrupted.npz")
            print(f"interrupted by signal {signum}, weights saved", flush=True)
        finally:
            try:
                free_gpu_memory()
            except Exception as error:  # noqa: BLE001 - last resort inside a signal handler
                print(f"gpu free failed: {error}", file=sys.stderr, flush=True)
            raise SystemExit(128 + signum)

    _signal.signal(_signal.SIGTERM, _handler)
    _signal.signal(_signal.SIGINT, _handler)


def restore_parameters(model, state):
    xp = get_array_module()
    for param, value in zip(model.parameters(), state):
        param.data[...] = xp.asarray(value)


def save_parameters(model, path: Path):
    arrays = {f"param_{i}": to_numpy(p.data) for i, p in enumerate(model.parameters())}
    np.savez(path, **arrays)


def load_parameters(model, path: Path):
    xp = get_array_module()
    state = np.load(path)
    for i, param in enumerate(model.parameters()):
        param.data[...] = xp.asarray(state[f"param_{i}"])


def save_training_log(train_losses, val_losses, val_f1_scores, thresholds, learning_rates, output_dir: Path):
    log = pd.DataFrame({
        "epoch": np.arange(1, len(train_losses) + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_f1": val_f1_scores,
        "threshold": thresholds,
        "lr": learning_rates,
    })
    log.to_csv(output_dir / "training_log.csv", index=False)


def sample_word_targets(input_ids, pad_id=0):
    targets = np.zeros(input_ids.shape[0], dtype=int)
    for row_idx, row in enumerate(input_ids):
        candidates = np.flatnonzero(row != pad_id)
        if len(candidates) == 0:
            targets[row_idx] = pad_id
        else:
            targets[row_idx] = int(row[np.random.choice(candidates)])
    return targets


def make_next_word_batch(input_ids, pad_id=0):
    prefixes = input_ids.copy()
    targets = np.zeros(input_ids.shape[0], dtype=int)
    for row_idx, row in enumerate(input_ids):
        tokens = np.flatnonzero(row != pad_id)
        if len(tokens) <= 1:
            targets[row_idx] = pad_id
            continue
        target_position = int(np.random.choice(tokens[1:]))
        targets[row_idx] = int(row[target_position])
        prefixes[row_idx, target_position:] = pad_id
    return prefixes, targets


def make_masked_word_batch(input_ids, pad_id=0, mask_id=1):
    masked = input_ids.copy()
    targets = np.zeros(input_ids.shape[0], dtype=int)
    for row_idx, row in enumerate(input_ids):
        tokens = np.flatnonzero(row != pad_id)
        if len(tokens) == 0:
            targets[row_idx] = pad_id
            continue
        target_position = int(np.random.choice(tokens))
        targets[row_idx] = int(row[target_position])
        masked[row_idx, target_position] = mask_id
    return masked, targets


def pretrain_word_mlp(model, dataset, args, vocabulary):
    if args.mlp_pretrain_epochs <= 0:
        return []

    word_head = Sequential(
        Linear(model.encoded_dim, args.mlp_pretrain_hidden),
        GELU(),
        Linear(args.mlp_pretrain_hidden, len(vocabulary)),
    )
    optimizer = AdamW(
        lr=args.mlp_pretrain_lr,
        params=list(model.parameters()) + list(word_head.parameters()),
        weight_decay=args.mlp_pretrain_weight_decay,
    )
    criterion = CrossEntropyLoss()
    history = []

    for epoch in range(1, args.mlp_pretrain_epochs + 1):
        model.train()
        word_head.train()
        losses = []
        for batch in iterate_batches(dataset, args.batch_size, shuffle=True):
            input_ids = batch["input_ids"]
            text_features = batch.get("text_features")
            if args.mlp_pretrain_task == "masked-word":
                model_input_ids, targets = make_masked_word_batch(
                    input_ids,
                    pad_id=vocabulary.pad_id,
                    mask_id=vocabulary.mask_id,
                )
            elif args.mlp_pretrain_task == "next-word":
                model_input_ids, targets = make_next_word_batch(
                    input_ids,
                    pad_id=vocabulary.pad_id,
                )
            else:
                model_input_ids = input_ids
                targets = sample_word_targets(input_ids, pad_id=vocabulary.pad_id)

            optimizer.zero_grad()
            embeddings = model.encode(model_input_ids, text_features)
            logits = word_head(embeddings)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            losses.append(float(loss.data))
            criterion.result = None
            del input_ids, model_input_ids, targets, embeddings, logits, loss, batch
            gc.collect()

        epoch_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "word_prediction_loss": epoch_loss})
        print(
            f"mlp_pretrain_epoch={epoch:03d} word_prediction_loss={epoch_loss:.4f}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(args.output_dir / "mlp_pretrain_log.csv", index=False)
    return history


def step_lr_scheduler(
    optimizer,
    args,
    epoch,
    train_losses,
    best_train_loss,
    stale_train_epochs,
    pulse_cooldown,
):
    if args.warmup_epochs > 0 and epoch <= args.warmup_epochs:
        optimizer.lr = max(args.min_lr, args.lr * epoch / args.warmup_epochs)
        return best_train_loss, stale_train_epochs, pulse_cooldown

    if args.scheduler == "cosine":
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        cosine = 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))
        optimizer.lr = args.min_lr + (args.lr - args.min_lr) * cosine
        return best_train_loss, stale_train_epochs, pulse_cooldown

    if args.scheduler == "decay":
        optimizer.lr = max(args.min_lr, optimizer.lr * args.lr_decay)
        return best_train_loss, stale_train_epochs, pulse_cooldown

    train_loss = train_losses[-1]
    if train_loss < best_train_loss - args.min_delta:
        best_train_loss = train_loss
        stale_train_epochs = 0
    else:
        stale_train_epochs += 1

    if (
        stale_train_epochs >= args.pulse_after
        and pulse_cooldown == 0
    ):
        optimizer.lr = max(optimizer.lr, args.lr) * args.pulse_factor
        pulse_cooldown = args.pulse_cooldown
        stale_train_epochs = 0
        print(f"LR pulse at epoch {epoch}: lr={optimizer.lr:.6g}")
    else:
        optimizer.lr = max(args.min_lr, optimizer.lr * args.lr_decay)
        pulse_cooldown = max(0, pulse_cooldown - 1)

    return best_train_loss, stale_train_epochs, pulse_cooldown


def save_metrics(metrics, output_dir: Path):
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def save_run_config(args, output_dir: Path):
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def save_error_analysis(texts, labels, predictions, scores, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({
        "text": texts,
        "true": labels,
        "pred": predictions,
        "score_toxic": scores,
    })
    frame["error_type"] = np.where(
        frame["true"] == frame["pred"],
        "correct",
        np.where(frame["pred"] == 1, "false_positive", "false_negative"),
    )
    errors = frame[frame["error_type"] != "correct"].copy()
    errors.to_csv(output_dir / "errors.csv", index=False)

    false_positive = (
        errors[errors["error_type"] == "false_positive"]
        .sort_values("score_toxic", ascending=False)
        .head(20)
    )
    false_negative = (
        errors[errors["error_type"] == "false_negative"]
        .sort_values("score_toxic", ascending=True)
        .head(20)
    )

    with open(output_dir / "error_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Lab 5 Error Analysis\n\n")
        f.write(f"Total test samples: {len(frame)}\n\n")
        f.write(f"Errors: {len(errors)}\n\n")
        f.write("## Error Counts\n\n")
        f.writelines(f"- {name}: {count}\n" for name, count in errors["error_type"].value_counts().items())

        f.write("\n## Top False Positives\n\n")
        for _, row in false_positive.iterrows():
            text = str(row["text"]).replace("\n", " ")
            f.write(f"- score={row['score_toxic']:.4f}: {text}\n")

        f.write("\n## Top False Negatives\n\n")
        for _, row in false_negative.iterrows():
            text = str(row["text"]).replace("\n", " ")
            f.write(f"- score={row['score_toxic']:.4f}: {text}\n")


def build_loss_landscape(args):
    command = [
        sys.executable,
        "-m",
        "nn_from_scratch.lab5.landscape",
        "--data",
        str(args.data),
        "--checkpoint-dir",
        str(args.output_dir / "checkpoints"),
        "--output-dir",
        str(args.output_dir),
        "--batch-size",
        str(args.batch_size),
        "--max-length",
        str(args.max_length),
        "--min-frequency",
        str(args.min_frequency),
        "--d-model",
        str(args.d_model),
        "--heads",
        str(args.heads),
        "--layers",
        str(args.layers),
        "--d-ff",
        str(args.d_ff),
        "--dropout",
        str(args.dropout),
        "--pooling",
        str(args.pooling),
        "--jk",
        str(args.jk),
        "--feature-dim",
        str((FEATURE_DIM if args.text_features else 0) + (TFIDF_DIM if args.tfidf_features else 0) + (NB_DIM if args.nb_features else 0)),
        "--test-size",
        str(args.test_size),
        "--deduplicate",
        str(args.deduplicate),
        "--clean-text" if args.clean_text else "--no-clean-text",
        "--punctuation-features" if args.punctuation_features else "--no-punctuation-features",
        "--normalize-obfuscated" if args.normalize_obfuscated else "--no-normalize-obfuscated",
        "--vectorizer",
        str(args.vectorizer),
        "--attention-mode",
        str(args.attention_mode),
        "--samples",
        str(args.landscape_samples),
        "--grid-size",
        str(args.landscape_grid_size),
        "--radius",
        str(args.landscape_radius),
        "--seed",
        str(args.seed),
    ]
    subprocess.run(command, check=True)


def main():
    args = parse_args()
    set_array_backend(args.array_backend, mem_limit_gb=args.gpu_mem_limit_gb)
    print(f"Array backend: {backend_name()}", flush=True)
    np.random.seed(args.seed)

    dataset_path = find_dataset_file(args.data)
    data = load_toxic_comments(dataset_path)
    if args.deduplicate != "none":
        before = len(data)
        data = deduplicate_toxic_comments(
            data,
            conflict_strategy=args.deduplicate,
        )
        print(f"Deduplicated dataset: {before} -> {len(data)} rows ({args.deduplicate})")
    if args.clean_text or args.punctuation_features or args.normalize_obfuscated:
        data = preprocess_toxic_comments(
            data,
            normalize_urls=args.clean_text,
            normalize_repeats=args.clean_text,
            normalize_obfuscated=args.normalize_obfuscated,
            add_punctuation_features=args.punctuation_features,
        )

    train_val_frame, test_frame = train_test_split(
        data,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=data["label"],
    )
    train_frame, val_frame = train_test_split(
        train_val_frame,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=train_val_frame["label"],
    )

    vocabulary = Vocabulary.build(
        train_frame["text"].tolist(),
        min_frequency=args.min_frequency,
        vectorizer=args.vectorizer,
    )
    if args.mlp_pretrain_epochs > 0 and args.mlp_pretrain_task == "masked-word":
        vocabulary.add_token(vocabulary.mask_token)

    idf_table = (
        build_idf_table(train_frame["text"].tolist()) if args.tfidf_features else {}
    )
    nb_table = (
        build_nb_table(train_frame["text"].tolist(), train_frame["label"].tolist())
        if args.nb_features else {}
    )

    train_dataset = ToxicCommentsDataset(
        texts=train_frame["text"].tolist(),
        labels=train_frame["label"].tolist(),
        vocabulary=vocabulary,
        max_length=args.max_length,
        augment=args.word_dropout > 0.0 or args.random_crop_prob > 0.0 or args.char_noise > 0.0,
        word_dropout=args.word_dropout,
        random_crop_prob=args.random_crop_prob,
        min_crop_ratio=args.min_crop_ratio,
        char_noise=args.char_noise,
        use_text_features=args.text_features,
        use_tfidf_features=args.tfidf_features,
        idf_table=idf_table,
        use_nb_features=args.nb_features,
        nb_table=nb_table,
        vectorizer=args.vectorizer,
        seed=args.seed,
    )
    test_dataset = ToxicCommentsDataset(
        texts=test_frame["text"].tolist(),
        labels=test_frame["label"].tolist(),
        vocabulary=vocabulary,
        max_length=args.max_length,
        use_text_features=args.text_features,
        use_tfidf_features=args.tfidf_features,
        idf_table=idf_table,
        use_nb_features=args.nb_features,
        nb_table=nb_table,
        vectorizer=args.vectorizer,
    )
    val_dataset = ToxicCommentsDataset(
        texts=val_frame["text"].tolist(),
        labels=val_frame["label"].tolist(),
        vocabulary=vocabulary,
        max_length=args.max_length,
        use_text_features=args.text_features,
        use_tfidf_features=args.tfidf_features,
        idf_table=idf_table,
        use_nb_features=args.nb_features,
        nb_table=nb_table,
        vectorizer=args.vectorizer,
    )

    model = ToxicTransformer(
        vocab_size=len(vocabulary),
        max_len=args.max_length,
        d_model=args.d_model,
        n_heads=args.heads,
        d_ff=args.d_ff,
        n_layers=args.layers,
        dropout=args.dropout,
        pad_id=vocabulary.pad_id,
        pooling=args.pooling,
        jk=args.jk,
        feature_dim=(FEATURE_DIM if args.text_features else 0) + (TFIDF_DIM if args.tfidf_features else 0) + (NB_DIM if args.nb_features else 0),
        attention_mode=args.attention_mode,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(args, args.output_dir)
    if args.tfidf_features:
        with open(args.output_dir / "idf.json", "w", encoding="utf-8") as f:
            json.dump(idf_table, f, ensure_ascii=False)
    if args.nb_features:
        with open(args.output_dir / "nb.json", "w", encoding="utf-8") as f:
            json.dump(nb_table, f, ensure_ascii=False)
    _install_graceful_shutdown(model, args.output_dir)
    if args.init_model_path is not None:
        load_parameters(model, args.init_model_path)

    pretrain_word_mlp(model, train_dataset, args, vocabulary)

    optimizer = AdamW(
        lr=args.lr,
        params=model.parameters(),
        weight_decay=args.weight_decay,
    )
    criterion = make_loss(args, train_frame["label"].to_numpy())
    best_val_f1 = -1.0
    best_threshold = 0.5
    best_state = snapshot_parameters(model)
    best_epoch = 0
    stale_epochs = 0
    stale_train_epochs = 0
    pulse_cooldown = 0
    best_train_loss = float("inf")
    train_losses = []
    val_losses = []
    val_f1_scores = []
    thresholds = []
    learning_rates = []
    hard_indices = np.array([], dtype=int)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_parameters(model, checkpoint_dir / "epoch_000.npz")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in iterate_batches(
            train_dataset,
            args.batch_size,
            shuffle=True,
            oversample_minority=args.oversample_minority,
            hard_indices=hard_indices,
            hard_example_factor=args.hard_example_factor,
        ):
            input_ids = batch["input_ids"]
            text_features = batch.get("text_features")
            labels = batch["label"]

            optimizer.zero_grad()
            embeddings = None
            if args.contrastive_weight > 0.0:
                embeddings = model.encode(input_ids, text_features)
                logits = model.classifier(embeddings)
            else:
                logits = model(input_ids, text_features)
            loss = criterion(logits, labels)
            if embeddings is not None:
                loss = loss + Tensor(args.contrastive_weight) * supervised_centroid_contrastive_loss(
                    embeddings,
                    labels,
                    margin=args.contrastive_margin,
                )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.data))
            criterion.result = None
            del input_ids, labels, logits, loss, embeddings, batch
            gc.collect()

        metrics, val_labels, _, val_scores = evaluate(model, val_dataset, args.batch_size, criterion)
        epoch_threshold, epoch_val_f1 = best_f1_threshold(
            val_labels,
            val_scores,
            grid_size=args.threshold_grid_size,
        )
        val_loss = metrics["loss"]
        train_losses.append(float(np.mean(losses)))
        val_losses.append(val_loss)
        val_f1_scores.append(epoch_val_f1)
        thresholds.append(epoch_threshold)
        learning_rates.append(float(optimizer.lr))
        save_parameters(model, checkpoint_dir / f"epoch_{epoch:03d}.npz")

        best_train_loss, stale_train_epochs, pulse_cooldown = step_lr_scheduler(
            optimizer=optimizer,
            args=args,
            epoch=epoch,
            train_losses=train_losses,
            best_train_loss=best_train_loss,
            stale_train_epochs=stale_train_epochs,
            pulse_cooldown=pulse_cooldown,
        )

        if args.hard_example_mining:
            hard_indices = find_misclassified_indices(
                model,
                train_dataset,
                args.batch_size,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_losses[-1]:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_f1={epoch_val_f1:.4f} "
            f"threshold={epoch_threshold:.3f} "
            f"lr={learning_rates[-1]:.6g}",
            flush=True,
        )

        if epoch_val_f1 > best_val_f1 + args.min_delta:
            best_val_f1 = epoch_val_f1
            best_threshold = epoch_threshold
            best_epoch = epoch
            stale_epochs = 0
            best_state = snapshot_parameters(model)
            save_parameters(model, args.output_dir / "best_transformer.npz")
        else:
            stale_epochs += 1

        if not args.disable_early_stopping and stale_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch}: validation F1 did not improve "
                f"for {args.patience} epochs. Best epoch: {best_epoch}."
            )
            break

    restore_parameters(model, best_state)
    save_parameters(model, args.output_dir / "best_transformer.npz")
    metrics, labels, predictions, scores = evaluate(
        model,
        test_dataset,
        args.batch_size,
        criterion,
        threshold=best_threshold,
    )
    metrics["threshold"] = best_threshold
    metrics["val_best_f1_at_threshold"] = best_val_f1
    metrics["best_epoch"] = best_epoch
    save_training_log(train_losses, val_losses, val_f1_scores, thresholds, learning_rates, args.output_dir)
    save_loss_curves(train_losses, val_losses, args.output_dir)
    save_evaluation_plots(labels, predictions, scores, args.output_dir)
    save_metrics(metrics, args.output_dir)
    save_error_analysis(
        texts=test_frame["text"].tolist(),
        labels=labels,
        predictions=predictions,
        scores=scores,
        output_dir=args.output_dir,
    )
    if args.build_loss_landscape:
        build_loss_landscape(args)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"Artifacts saved to: {args.output_dir}")
    free_gpu_memory()


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
