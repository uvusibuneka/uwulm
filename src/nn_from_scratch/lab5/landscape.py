import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

from nn_from_scratch.core.autograd import CrossEntropyLoss
from nn_from_scratch.lab5.data import (
    FEATURE_DIM,
    NB_DIM,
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
from nn_from_scratch.lab5.train import iterate_batches


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a 3D loss landscape for the NumPy/autograd Transformer."
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw/russian_comments_from_2ch_pikabu.csv"))
    parser.add_argument("--model-path", type=Path, default=Path("outputs/lab5/best_transformer.npz"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/lab5/checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab5"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pooling", choices=("mean", "max", "cls", "attn", "meanmax"), default="mean")
    parser.add_argument("--jk", choices=("none", "concat"), default="none")
    parser.add_argument("--feature-dim", type=int, default=0)
    parser.add_argument("--text-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tfidf-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--nb-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--deduplicate", choices=("none", "max", "drop"), default="max")
    parser.add_argument("--vectorizer", choices=("word", "char-ngram"), default="word")
    parser.add_argument("--attention-mode", choices=("standard", "bidirectional"), default="standard")
    parser.add_argument("--clean-text", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--punctuation-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--normalize-obfuscated", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--grid-size", type=int, default=17)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-only", action=argparse.BooleanOptionalAction, default=False,
                        help="Random filter-normalized directions around --model-path, no checkpoints.")
    return parser.parse_args()


def load_parameters(path: Path):
    state = np.load(path)
    return [state[f"param_{i}"].copy() for i in range(len(state.files))]


def restore_parameters(model, path: Path):
    params = load_parameters(path)
    for param, value in zip(model.parameters(), params):
        param.data[...] = value


def list_checkpoints(checkpoint_dir: Path):
    return sorted(checkpoint_dir.glob("epoch_*.npz"))


def flatten(params):
    return np.concatenate([param.reshape(-1) for param in params])


def unflatten(vector, template_params):
    params = []
    offset = 0
    for template in template_params:
        size = template.size
        params.append(vector[offset:offset + size].reshape(template.shape))
        offset += size
    return params


def set_flat_parameters(model, flat_vector, template_params):
    values = unflatten(flat_vector, template_params)
    for param, value in zip(model.parameters(), values):
        param.data[...] = value


def normalize_direction(direction):
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero direction.")
    return direction / norm


def build_trajectory_basis(checkpoint_paths, seed):
    if len(checkpoint_paths) < 2:
        raise ValueError(
            "Need at least epoch_000.npz and one later checkpoint to build a training trajectory."
        )

    checkpoint_params = [load_parameters(path) for path in checkpoint_paths]
    template = checkpoint_params[0]
    flat_points = [flatten(params) for params in checkpoint_params]
    start = flat_points[0]
    end = flat_points[-1]
    raw_x = end - start
    norm_x = np.linalg.norm(raw_x)
    if norm_x == 0.0:
        raise ValueError("Initial and final checkpoints are identical.")
    dir_x = raw_x / norm_x

    rng = np.random.default_rng(seed)
    raw_y = rng.normal(size=start.shape)
    raw_y = raw_y - np.dot(raw_y, dir_x) * dir_x
    dir_y = normalize_direction(raw_y)

    coords = []
    for point in flat_points:
        delta = point - start
        coords.append((float(np.dot(delta, dir_x)), float(np.dot(delta, dir_y))))

    return template, start, dir_x, dir_y, coords


def random_filter_dirs(template_params, seed):
    """Two orthogonal Gaussian directions, Goldstein-style filter normalization."""
    rng = np.random.default_rng(seed)
    dirs = []
    for _ in range(2):
        parts = []
        for param in template_params:
            gauss = rng.normal(size=param.shape)
            if gauss.ndim >= 2:
                axes = tuple(range(1, gauss.ndim))
                weight_norm = np.linalg.norm(param, axis=axes, keepdims=True)
                gauss_norm = np.linalg.norm(gauss, axis=axes, keepdims=True)
            else:
                weight_norm = np.linalg.norm(param)
                gauss_norm = np.linalg.norm(gauss)
            parts.append(gauss * (weight_norm / max(float(np.mean(gauss_norm)), 1e-12)))
        flat = np.concatenate([part.reshape(-1) for part in parts])
        dirs.append(flat / np.linalg.norm(flat))
    dir_x = dirs[0]
    raw_y = dirs[1] - np.dot(dirs[1], dir_x) * dir_x
    return dir_x, normalize_direction(raw_y)


def random_basis(model, seed):
    template = [param.data.copy() for param in model.parameters()]
    start = flatten(template)
    dir_x, dir_y = random_filter_dirs(template, seed)
    return template, start, dir_x, dir_y, [(0.0, 0.0)]


def snapshot_parameters(model):
    return [param.data.copy() for param in model.parameters()]


def make_landscape_dataset(args):
    data = load_toxic_comments(args.data)
    if args.deduplicate != "none":
        data = deduplicate_toxic_comments(data, conflict_strategy=args.deduplicate)
    if args.clean_text or args.punctuation_features or args.normalize_obfuscated:
        data = preprocess_toxic_comments(
            data,
            normalize_urls=args.clean_text,
            normalize_repeats=args.clean_text,
            normalize_obfuscated=args.normalize_obfuscated,
            add_punctuation_features=args.punctuation_features,
        )
    train_val_frame, _ = train_test_split(
        data,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=data["label"],
    )
    train_frame, _ = train_test_split(
        train_val_frame,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=train_val_frame["label"],
    )
    if args.samples and len(train_frame) > args.samples:
        train_subset, _ = train_test_split(
            train_frame,
            train_size=args.samples,
            random_state=args.seed,
            stratify=train_frame["label"],
        )
    else:
        train_subset = train_frame

    vocabulary = Vocabulary.build(
        train_frame["text"].tolist(),
        min_frequency=args.min_frequency,
        vectorizer=args.vectorizer,
    )
    use_text = args.text_features or (args.feature_dim > 0 and not (
        args.tfidf_features or args.nb_features))
    idf_table = (
        build_idf_table(train_frame["text"].tolist()) if args.tfidf_features else {}
    )
    nb_table = (
        build_nb_table(train_frame["text"].tolist(), train_frame["label"].tolist())
        if args.nb_features else {}
    )
    return ToxicCommentsDataset(
        texts=train_subset["text"].tolist(),
        labels=train_subset["label"].tolist(),
        vocabulary=vocabulary,
        max_length=args.max_length,
        use_text_features=use_text,
        use_tfidf_features=args.tfidf_features,
        idf_table=idf_table,
        use_nb_features=args.nb_features,
        nb_table=nb_table,
        vectorizer=args.vectorizer,
    ), vocabulary


def mean_loss(model, dataset, batch_size):
    criterion = CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    model.eval()
    for batch in iterate_batches(dataset, batch_size, shuffle=False):
        labels = batch["label"]
        logits = model(batch["input_ids"], batch.get("text_features"))
        loss = criterion(logits, labels)
        batch_size_actual = len(labels)
        total_loss += float(loss.data) * batch_size_actual
        total_samples += batch_size_actual
        criterion.result = None
        del labels, logits, loss, batch
        gc.collect()
    return total_loss / total_samples if total_samples else float("nan")


def plot_landscape(alphas, betas, losses, trajectory, output_path: Path):
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=alphas,
            y=betas,
            z=losses,
            colorscale="Viridis",
            colorbar={"title": "Loss"},
            opacity=0.85,
            name="train loss",
        )
    )

    traj_x = [point["alpha"] for point in trajectory]
    traj_y = [point["beta"] for point in trajectory]
    traj_z = [point["loss"] for point in trajectory]
    traj_text = [f"epoch {point['epoch']}: loss={point['loss']:.4f}" for point in trajectory]
    fig.add_trace(
        go.Scatter3d(
            x=traj_x,
            y=traj_y,
            z=traj_z,
            mode="lines+markers",
            marker={"size": 5, "color": "red"},
            line={"color": "red", "width": 6},
            text=traj_text,
            hovertemplate="%{text}<extra>training trajectory</extra>",
            name="training trajectory",
        )
    )

    fig.update_layout(
        title="Lab 5 Train Loss Landscape With Training Trajectory",
        scene={
            "xaxis_title": "training direction",
            "yaxis_title": "orthogonal direction",
            "zaxis_title": "CrossEntropyLoss",
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 45},
    )
    fig.write_html(output_path)


def effective_feature_dim(args) -> int:
    return ((FEATURE_DIM if args.text_features or args.feature_dim > 0 else 0)
            + (TFIDF_DIM if args.tfidf_features else 0)
            + (NB_DIM if args.nb_features else 0))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset, vocabulary = make_landscape_dataset(args)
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
        feature_dim=effective_feature_dim(args),
        attention_mode=args.attention_mode,
    )
    checkpoint_paths = list_checkpoints(args.checkpoint_dir)
    if args.random_only:
        load_state = np.load(args.model_path)
        for i, param in enumerate(model.parameters()):
            param.data[...] = load_state[f"param_{i}"]
        template, start, dir_x, dir_y, trajectory_coords = random_basis(model, args.seed)
        train_length = args.radius
    else:
        template, start, dir_x, dir_y, trajectory_coords = build_trajectory_basis(
            checkpoint_paths,
            args.seed,
        )
        train_length = max(alpha for alpha, _ in trajectory_coords)
    margin = args.radius * train_length
    alphas = np.linspace(-margin, train_length + margin, args.grid_size)
    betas = np.linspace(-margin, margin, args.grid_size)
    losses = np.zeros((len(betas), len(alphas)), dtype=float)

    for i, beta in enumerate(betas):
        for j, alpha in enumerate(alphas):
            set_flat_parameters(model, start + alpha * dir_x + beta * dir_y, template)
            losses[i, j] = mean_loss(model, dataset, args.batch_size)

    trajectory = []
    for epoch, (alpha, beta) in enumerate(trajectory_coords):
        set_flat_parameters(model, start + alpha * dir_x + beta * dir_y, template)
        trajectory.append(
            {
                "epoch": epoch,
                "alpha": alpha,
                "beta": beta,
                "loss": mean_loss(model, dataset, args.batch_size),
            }
        )

    grid = pd.DataFrame(
        [
            {"alpha": alpha, "beta": beta, "loss": losses[i, j]}
            for i, beta in enumerate(betas)
            for j, alpha in enumerate(alphas)
        ]
    )
    pd.DataFrame(trajectory).to_csv(args.output_dir / "loss_trajectory.csv", index=False)
    grid.to_csv(args.output_dir / "loss_landscape.csv", index=False)
    np.savez(
        args.output_dir / "loss_landscape.npz",
        alphas=alphas,
        betas=betas,
        losses=losses,
    )
    plot_landscape(alphas, betas, losses, trajectory, args.output_dir / "loss_landscape.html")

    print(f"Trajectory start loss: {trajectory[0]['loss']:.4f}")
    print(f"Trajectory end loss: {trajectory[-1]['loss']:.4f}")
    print(f"Min loss on grid: {losses.min():.4f}")
    print(f"Saved train loss landscape: {args.output_dir / 'loss_landscape.html'}")


if __name__ == "__main__":
    main()
