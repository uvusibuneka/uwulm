import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ELEMENTS = ("Mo", "S", "Se", "W")
CUTOFF = 4.0


@dataclass
class CrystalGraph:
    graph_id: str
    z: np.ndarray
    degree: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    dist: np.ndarray
    counts: np.ndarray
    global_features: np.ndarray
    target: float


def build_crystal_graph(path, target):
    with path.open(encoding="utf-8") as file:
        structure = json.load(file)
    lattice = np.asarray(structure["lattice"]["matrix"])
    sites = structure["sites"]
    coordinates = np.asarray([site["abc"] for site in sites]) @ lattice
    z = np.asarray([ELEMENTS.index(site["species"][0]["element"]) + 1 for site in sites])
    images = np.asarray(list(itertools.product((-1, 0, 1), repeat=3))) @ lattice
    src, dst = np.triu_indices(len(z), k=1)
    delta = coordinates[src, None] - coordinates[dst, None] + images[None]
    dist = np.linalg.norm(delta, axis=-1).min(axis=1)
    mask = dist < CUTOFF
    src, dst, dist = src[mask], dst[mask], dist[mask]
    src, dst = np.r_[src, dst], np.r_[dst, src]
    degree = np.bincount(dst, minlength=len(z)).astype(np.float32)
    degree /= max(degree.max(), 1)
    counts = np.bincount(z, minlength=5)[1:] / len(z)
    a, b, c = np.linalg.norm(lattice, axis=1)
    features = np.r_[
        counts,
        len(z) / 192,
        (192 - len(z)) / 192,
        a / 25,
        b / 25,
        c / 15,
        abs(np.linalg.det(lattice)) / 8000,
    ]

    return CrystalGraph(path.stem, z, degree, src, dst, np.r_[dist, dist], counts, features, target)


def load_graphs(data_dir):
    data_dir = Path(data_dir)
    with (data_dir / "targets.csv").open(encoding="utf-8") as file:
        targets = {row["_id"]: float(row["band_gap"]) for row in csv.DictReader(file)}
    cache = data_dir.parent.parent / "processed/lab6_idao2022_cutoff4_rbf32_max4.npz"

    if not cache.exists():
        graphs = [
            build_crystal_graph(path, targets[path.stem])
            for path in sorted((data_dir / "structures").glob("*.json"))
            if path.stem in targets
        ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            ids=np.asarray([g.graph_id for g in graphs]),
            targets=np.asarray([g.target for g in graphs]),
            counts=np.stack([g.counts for g in graphs]),
            global_features=np.stack([g.global_features for g in graphs]),
            node_offsets=np.r_[0, np.cumsum([len(g.z) for g in graphs])],
            edge_offsets=np.r_[0, np.cumsum([len(g.src) for g in graphs])],
            **{
                key: np.concatenate([getattr(g, key) for g in graphs])
                for key in ("z", "degree", "src", "dst", "dist")
            },
        )

        return graphs

    with np.load(cache, allow_pickle=False) as data:
        nodes, edges = data["node_offsets"], data["edge_offsets"]
        ids = data["ids"].astype(str)
        z, degree, src, dst, dist, counts, features = (
            data[key] for key in ("z", "degree", "src", "dst", "dist", "counts", "global_features")
        )
        return [
            CrystalGraph(
                graph_id,
                z[nodes[i] : nodes[i + 1]],
                degree[nodes[i] : nodes[i + 1]],
                src[edges[i] : edges[i + 1]],
                dst[edges[i] : edges[i + 1]],
                dist[edges[i] : edges[i + 1]],
                counts[i],
                features[i],
                targets[graph_id],
            )
            for i, graph_id in enumerate(ids)
        ]


def collate_graphs(graphs, features):
    n = max(len(graph.z) for graph in graphs)
    x = np.zeros((len(graphs), n, 5), np.float32)
    adjacency = np.zeros((len(graphs), n, n), np.float32)
    mask = np.zeros((len(graphs), n, 1), np.float32)

    for i, graph in enumerate(graphs):
        size = len(graph.z)
        x[i, :size, :4] = np.eye(4, dtype=np.float32)[graph.z.astype(int) - 1]
        x[i, :size, 4] = graph.degree
        adjacency[i, graph.dst, graph.src] = 1
        adjacency[i, np.arange(size), np.arange(size)] = 1
        mask[i, :size] = 1

    inv_degree = np.maximum(adjacency.sum(axis=-1), 1) ** -0.5
    adjacency *= inv_degree[:, :, None] * inv_degree[:, None, :]
    return x, adjacency, mask, features


def stratified_split(
    graphs: list[CrystalGraph],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):

    groups: dict[tuple[float, ...], list[int]] = {}
    for index, graph in enumerate(graphs):
        key = tuple(np.round(graph.counts, 4).tolist())
        groups.setdefault(key, []).append(index)

    rng = np.random.default_rng(seed)
    train_indices, val_indices, test_indices = [], [], []

    for key in sorted(groups):
        indices = np.asarray(groups[key])
        rng.shuffle(indices)
        n = len(indices)
        n_val = int(round(n * val_ratio)) if n >= 4 else (1 if n == 3 else 0)
        n_test = int(round(n * (1.0 - train_ratio - val_ratio))) if n >= 4 else (1 if n == 3 else 0)
        n_train = n - n_val - n_test
        train_indices.extend(indices[:n_train].tolist())
        val_indices.extend(indices[n_train : n_train + n_val].tolist())
        test_indices.extend(indices[n_train + n_val :].tolist())

    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(val_indices), dtype=np.int64),
        np.asarray(sorted(test_indices), dtype=np.int64),
    )


def regression_metrics(prediction, target, threshold: float = 0.02) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    error = prediction - target
    mse = float(np.mean(error**2))
    variance = float(np.sum((target - target.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - np.sum(error**2) / variance) if variance > 0 else 0.0,
        "ewt": float(np.mean(np.abs(error) < threshold)),
        "threshold": float(threshold),
        "n": int(len(target)),
    }
