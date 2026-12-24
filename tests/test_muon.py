import numpy as np

from nn_from_scratch.core.autograd import Tensor
from nn_from_scratch.core.optimizers import Muon, newton_schulz


def test_newton_schulz_rectangular_fp32():
    gradient = np.random.default_rng(42).normal(size=(128, 16)).astype(np.float16)
    update = newton_schulz(gradient)
    assert update.shape == gradient.shape
    assert update.dtype == np.float32
    np.testing.assert_allclose(update, newton_schulz(gradient.T).T, atol=1e-5)
    singular_values = np.linalg.svd(update, compute_uv=False)
    assert np.all((singular_values > 0.5) & (singular_values < 1.5))


def test_muon_momentum_and_weight_decay():
    parameter = Tensor(np.ones((12, 8), dtype=np.float32))
    optimizer = Muon([parameter], lr=0.02, weight_decay=0.1)
    optimizer.step()
    np.testing.assert_allclose(parameter.data, 1 - 0.02 * 0.1)
    parameter.grad[:] = np.random.default_rng(1).normal(size=parameter.data.shape)
    optimizer.step()
    before = parameter.data.copy()
    optimizer.zero_grad()
    optimizer.step()
    assert np.isfinite(parameter.data).all()
    assert not np.allclose(parameter.data, before * (1 - 0.02 * 0.1))
