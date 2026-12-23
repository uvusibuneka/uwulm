import numpy as np
import pytest

from nn_from_scratch.lab6.crystal_model import CrystalGNN


@pytest.mark.parametrize("attention", ["uniform", "dot", "edge"])
@pytest.mark.parametrize("pooling", ["mean", "meanmax"])
def test_graph_attention_normalization_and_gradients(attention, pooling):
    model = CrystalGNN(d_model=8, n_layers=1, edge_dim=3, global_dim=2,
                       dropout=0, pooling=pooling, attention=attention)
    batch = dict(
        z=np.array([[1, 2, 3, 4]]), degree=np.array([[1, 3, 2, 1]]),
        mask=np.ones((1, 4)), src=np.array([0, 2, 3, 1]),
        dst=np.array([1, 1, 1, 2]), edge=np.random.default_rng(1).normal(size=(4, 3)),
    )
    batch["global"] = np.zeros((1, 2))
    prediction, cache = model(batch)
    weights = cache["block_caches"][0]["attention"]
    np.testing.assert_allclose([weights[:3].sum(), weights[3]], [1, 1], atol=1e-6)
    model.zero_grad()
    model.backward(np.ones_like(prediction))
    for parameter in (model.embedding, model.blocks[0]["w_gate"]):
        index = np.unravel_index(np.abs(parameter.grad).argmax(), parameter.data.shape)
        analytic = parameter.grad[index]
        original = parameter.data[index]
        epsilon = 1e-3
        parameter.data[index] = original + epsilon
        upper = model(batch)[0].item()
        parameter.data[index] = original - epsilon
        lower = model(batch)[0].item()
        parameter.data[index] = original
        assert analytic == pytest.approx((upper - lower) / (2 * epsilon), abs=3e-4, rel=0.02)
