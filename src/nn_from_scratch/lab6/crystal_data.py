from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ELEMENTS = ("Mo", "S", "Se", "W")
ELEMENT_TO_INDEX = {element: index + 1 for index, element in enumerate(ELEMENTS)}
PAD_INDEX = 0
VOCAB_SIZE = len(ELEMENTS) + 1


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


def read_pymatgen_structure(path: Path):

    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    lattice = np.asarray(payload["lattice"]["matrix"], dtype=float)
    sites = payload["sites"]
    fractional = np.asarray([site["abc"] for site in sites], dtype=float)
    elements = [site["species"][0]["element"] for site in sites]
    return lattice, fractional, elements


def _periodic_shifts(lattice: np.ndarray) -> np.ndarray:

    images = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    return images @ lattice


def build_crystal_graph(
    lattice: np.ndarray,
    fractional: np.ndarray,
    elements: list[str],
    target: float,
    graph_id: str = "",
    cutoff: float = 4.0,
) -> CrystalGraph:


    lattice = np.asarray(lattice, dtype=float)
    fractional = np.asarray(fractional, dtype=float)
    n_atoms = len(fractional)
    if n_atoms == 0:
        raise ValueError("a structure must contain at least one atom")

    cartesian = fractional @ lattice
    shifts = _periodic_shifts(lattice)


    pair_i, pair_j = np.triu_indices(n_atoms, k=1)
    delta = (
        cartesian[pair_i][:, None, :]
        - cartesian[pair_j][:, None, :]
        + shifts[None, :, :]
    )
    pair_dist = np.sqrt(np.sum(delta * delta, axis=-1)).min(axis=1)

    keep = pair_dist < cutoff
    src_pair = pair_i[keep]
    dst_pair = pair_j[keep]
    dist_pair = pair_dist[keep].astype(np.float32)

    src = np.concatenate([src_pair, dst_pair]).astype(np.int32)
    dst = np.concatenate([dst_pair, src_pair]).astype(np.int32)
    dist = np.concatenate([dist_pair, dist_pair]).astype(np.float32)

    z = np.asarray([ELEMENT_TO_INDEX.get(element, PAD_INDEX) for element in elements], dtype=np.int8)
    raw_degree = np.bincount(dst, minlength=n_atoms).astype(np.float32)
    max_degree = max(float(raw_degree.max()), 1.0)
    degree = raw_degree / max_degree

    counts = np.asarray(
        [sum(element == name for element in elements) for name in ELEMENTS],
        dtype=np.float32,
    )
    counts = counts / max(n_atoms, 1)


    a = float(np.linalg.norm(lattice[0]))
    b = float(np.linalg.norm(lattice[1]))
    c = float(np.linalg.norm(lattice[2]))
    volume = float(abs(np.linalg.det(lattice)))
    global_features = np.concatenate(
        [
            counts,
            np.asarray(
                [
                    n_atoms / 192.0,
                    (192.0 - n_atoms) / 192.0,
                    a / 25.0,
                    b / 25.0,
                    c / 15.0,
                    volume / 8000.0,
                ],
                dtype=np.float32,
            ),
        ]
    )

    return CrystalGraph(
        graph_id=graph_id,
        z=z,
        degree=degree,
        src=src,
        dst=dst,
        dist=dist,
        counts=counts,
        global_features=global_features.astype(np.float32),
        target=float(target),
    )


def load_targets(csv_path: Path) -> dict[str, float]:
    targets: dict[str, float] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            targets[row["_id"]] = float(row["band_gap"])
    return targets


def _cache_name(cutoff: float, n_rbf: int, radius: float) -> str:
    return f"lab6_idao2022_cutoff{cutoff:g}_rbf{n_rbf}_max{radius:g}.npz"


def _graphs_from_cache(path: Path, targets: dict[str, float] | None = None):
    data = np.load(path, allow_pickle=False)
    node_offsets = data["node_offsets"]
    edge_offsets = data["edge_offsets"]
    z = data["z"]
    degree = data["degree"]
    src = data["src"]
    dst = data["dst"]
    dist = data["dist"]
    counts = data["counts"]
    global_features = data["global_features"]
    cached_targets = data["targets"]
    ids = data["ids"].astype(str)

    graphs = []
    for index, graph_id in enumerate(ids):
        n0, n1 = int(node_offsets[index]), int(node_offsets[index + 1])
        e0, e1 = int(edge_offsets[index]), int(edge_offsets[index + 1])
        target = float(cached_targets[index])
        if targets is not None and graph_id in targets:
            target = float(targets[graph_id])
        graphs.append(
            CrystalGraph(
                graph_id=graph_id,
                z=z[n0:n1],
                degree=degree[n0:n1],
                src=src[e0:e1],
                dst=dst[e0:e1],
                dist=dist[e0:e1],
                counts=counts[index],
                global_features=global_features[index],
                target=target,
            )
        )
    return graphs


def load_or_build_graphs(
    data_dir: Path,
    cache_path: Path | None = None,
    cutoff: float = 4.0,
    n_rbf: int = 32,
    force: bool = False,
):

    data_dir = Path(data_dir)
    structures_dir = data_dir / "structures"
    targets_path = data_dir / "targets.csv"
    if not structures_dir.is_dir():
        raise FileNotFoundError(f"structures directory not found: {structures_dir}")
    if not targets_path.is_file():
        raise FileNotFoundError(f"targets.csv not found: {targets_path}")

    targets = load_targets(targets_path)
    radius = max(cutoff, 1.0)
    if cache_path is None:
        cache_path = data_dir.parent.parent / "processed" / _cache_name(cutoff, n_rbf, radius)
    cache_path = Path(cache_path)

    if cache_path.is_file() and not force:
        return _graphs_from_cache(cache_path, targets)

    files = sorted(structures_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no *.json structures in {structures_dir}")

    graphs: list[CrystalGraph] = []
    for path in files:
        graph_id = path.stem
        if graph_id not in targets:
            continue
        lattice, fractional, elements = read_pymatgen_structure(path)
        graphs.append(
            build_crystal_graph(
                lattice=lattice,
                fractional=fractional,
                elements=elements,
                target=targets[graph_id],
                graph_id=graph_id,
                cutoff=cutoff,
            )
        )

    _save_cache(cache_path, graphs)
    return graphs


def _save_cache(path: Path, graphs: list[CrystalGraph]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    node_offsets = [0]
    edge_offsets = [0]
    for graph in graphs:
        node_offsets.append(node_offsets[-1] + len(graph.z))
        edge_offsets.append(edge_offsets[-1] + len(graph.src))

    payload = {
        "ids": np.asarray([graph.graph_id for graph in graphs], dtype="U32"),
        "z": np.concatenate([graph.z for graph in graphs]).astype(np.int8),
        "degree": np.concatenate([graph.degree for graph in graphs]).astype(np.float32),
        "src": np.concatenate([graph.src for graph in graphs]).astype(np.int32),
        "dst": np.concatenate([graph.dst for graph in graphs]).astype(np.int32),
        "dist": np.concatenate([graph.dist for graph in graphs]).astype(np.float32),
        "counts": np.stack([graph.counts for graph in graphs]).astype(np.float32),
        "global_features": np.stack([graph.global_features for graph in graphs]).astype(np.float32),
        "targets": np.asarray([graph.target for graph in graphs], dtype=np.float32),
        "node_offsets": np.asarray(node_offsets, dtype=np.int64),
        "edge_offsets": np.asarray(edge_offsets, dtype=np.int64),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as file:
        np.savez_compressed(file, **payload)
    tmp_path.replace(path)


def rbf_parameters(cutoff: float, n_rbf: int):
    centers = np.linspace(0.0, cutoff, n_rbf, dtype=np.float32)
    spacing = float(centers[1] - centers[0]) if n_rbf > 1 else cutoff
    width = max(spacing * 0.5, 1e-3)
    return centers, width


def edge_features(dist: np.ndarray, centers: np.ndarray, width: float, cutoff: float):

    dist = np.asarray(dist, dtype=np.float32)
    rbf = np.exp(-0.5 * ((dist[:, None] - centers[None, :]) / width) ** 2)
    return np.concatenate([rbf, (dist / max(cutoff, 1e-6))[:, None]], axis=1).astype(np.float32)


def collate_graphs(
    graphs: list[CrystalGraph],
    centers: np.ndarray,
    width: float,
    cutoff: float,
):


    batch_size = len(graphs)
    n_max = max(len(graph.z) for graph in graphs)

    z = np.zeros((batch_size, n_max), dtype=np.int64)
    degree = np.zeros((batch_size, n_max), dtype=np.float32)
    mask = np.zeros((batch_size, n_max), dtype=np.float32)

    src_parts = []
    dst_parts = []
    dist_parts = []
    for batch_index, graph in enumerate(graphs):
        n_atoms = len(graph.z)
        offset = batch_index * n_max
        z[batch_index, :n_atoms] = graph.z
        degree[batch_index, :n_atoms] = graph.degree
        mask[batch_index, :n_atoms] = 1.0
        src_parts.append(graph.src.astype(np.int64) + offset)
        dst_parts.append(graph.dst.astype(np.int64) + offset)
        dist_parts.append(graph.dist)

    src = np.concatenate(src_parts) if src_parts else np.empty(0, dtype=np.int64)
    dst = np.concatenate(dst_parts) if dst_parts else np.empty(0, dtype=np.int64)
    dist = np.concatenate(dist_parts) if dist_parts else np.empty(0, dtype=np.float32)

    return {
        "z": z,
        "degree": degree,
        "mask": mask,
        "src": src,
        "dst": dst,
        "edge": edge_features(dist, centers, width, cutoff),
        "global": np.stack([graph.global_features for graph in graphs]).astype(np.float32),
        "y": np.asarray([graph.target for graph in graphs], dtype=np.float32),
        "ids": [graph.graph_id for graph in graphs],
        "n_max": n_max,
        "n_nodes": batch_size * n_max,
    }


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
        val_indices.extend(indices[n_train:n_train + n_val].tolist())
        test_indices.extend(indices[n_train + n_val:].tolist())

    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(val_indices), dtype=np.int64),
        np.asarray(sorted(test_indices), dtype=np.int64),
    )


def regression_metrics(prediction, target, threshold: float = 0.02) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    error = prediction - target
    mse = float(np.mean(error ** 2))
    variance = float(np.sum((target - target.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - np.sum(error ** 2) / variance) if variance > 0 else 0.0,
        "ewt": float(np.mean(np.abs(error) < threshold)),
        "threshold": float(threshold),
        "n": int(len(target)),
    }


def energy_within_threshold_curve(prediction, target, thresholds=None):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    if thresholds is None:
        thresholds = np.linspace(0.0, 0.30, 121)
    errors = np.abs(prediction - target)
    return np.asarray(thresholds), np.asarray([np.mean(errors < t) for t in thresholds])

