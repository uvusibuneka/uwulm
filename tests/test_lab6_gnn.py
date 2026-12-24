import numpy as np
import pytest

from nn_from_scratch.core.backend import set_array_backend
from nn_from_scratch.lab6.model import GCN
from nn_from_scratch.lab6.train import composition_baseline
from nn_from_scratch.lab6.data import CrystalGraph, collate_graphs


def graph(z, target=0.0):
    n = len(z)
    src = np.r_[np.arange(n - 1), np.arange(1, n)]
    dst = np.r_[np.arange(1, n), np.arange(n - 1)]
    return CrystalGraph(
        "test",
        np.asarray(z),
        np.ones(n),
        src,
        dst,
        np.ones(len(src)),
        np.bincount(z, minlength=5)[1:] / n,
        np.zeros(10),
        target,
    )


def test_gcn_normalization_gradient_and_padding():
    set_array_backend("numpy")
    np.random.seed(42)
    model = GCN()
    sample = graph([1, 2, 3])
    features = np.zeros((1, 10), dtype=np.float32)
    batch = collate_graphs([sample], features)
    cross = 1 / np.sqrt(6)
    np.testing.assert_allclose(
        batch[1][0], [[0.5, cross, 0], [cross, 1 / 3, cross], [0, cross, 0.5]], rtol=1e-6
    )
    pred = model(batch)
    model.zero_grad()
    pred.backward()
    param = model.layers[0].W
    index = np.unravel_index(abs(param.grad).argmax(), param.grad.shape)
    analytic = param.grad[index]
    original = param.data[index]
    eps = 1e-3
    param.data[index] = original + eps
    upper = model(batch).data.item()
    param.data[index] = original - eps
    lower = model(batch).data.item()
    param.data[index] = original
    assert analytic == pytest.approx((upper - lower) / (2 * eps), abs=3e-4, rel=0.02)
    padded = collate_graphs([sample, graph([1, 2, 3, 4])], np.zeros((2, 10), dtype=np.float32))
    assert model(padded).data[0, 0] == pytest.approx(pred.data[0, 0], abs=1e-6)
    x, adjacency, mask, features = batch
    adjacency[:] = 0
    assert model((x, adjacency, mask, features)).data.item() != pytest.approx(pred.data.item())


def test_composition_baseline_use_train_only():
    graphs = [graph([1, 2]), graph([2, 1]), graph([1, 3])]
    offsets, _ = composition_baseline(graphs, np.array([1.0, 99.0, 100.0]), np.array([0]))
    np.testing.assert_array_equal(offsets, [1.0, 1.0, 1.0])
