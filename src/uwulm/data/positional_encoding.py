import math
import numpy as np

from ..training.autograd import Tensor
from ..training.backend import get_array_module
from ..training.layers import Module


class PositionalEncoding(Module):
    def __init__(self, d_model, max_len=5000, base=10000.0):
        np = get_array_module()
        assert d_model % 2 == 0, "d_model должен быть чётным"
        self.d_model = d_model
        self.max_len = max_len
        self.base = base

        pe = np.zeros((max_len, d_model))
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * (-math.log(base) / d_model))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)
        self.pe = pe

    def forward(self, x):
        T = x.data.shape[1]
        assert T <= self.max_len, f"T={T} > max_len={self.max_len}"
        return x + Tensor(self.pe[:T])

class RoPE:
    def __init__(self, d_head, base=10000.0, max_len=4096):
        np = get_array_module()
        assert d_head % 2 == 0, "d_head должен быть чётным"
        self.d_head = d_head
        self.base = base
        self.max_len = max_len

        i = np.arange(0, d_head, 2, dtype=float)
        inv_freq = base ** (-i / d_head)
        self.inv_freq = inv_freq
        angles = np.arange(max_len)[:, None] * inv_freq[None, :]
        self._cos = np.cos(angles)
        self._sin = np.sin(angles)

    def _get_cos_sin(self, positions):
        if positions is None:
            T = None
            raise ValueError("positions обязателен")
        return self._cos[positions], self._sin[positions]

    def apply(self, x, positions=None):
        np = get_array_module()
        shape = x.data.shape
        assert shape[-1] == self.d_head, f"last dim {shape[-1]} != d_head {self.d_head}"

        T = shape[-2]
        if positions is None:
            positions = np.arange(T)
        positions = np.asarray(positions)
        assert positions.shape == (T,), f"positions shape {positions.shape} != ({T},)"

        cos = self._cos[positions]
        sin = self._sin[positions]

        x_pairs = x.reshape(*shape[:-1], self.d_head // 2, 2)
        x0 = x_pairs[..., 0]
        x1 = x_pairs[..., 1]

        cos_t = Tensor(cos)
        sin_t = Tensor(sin)

        out0 = x0 * cos_t - x1 * sin_t
        out1 = x0 * sin_t + x1 * cos_t

        return _stack([out0, out1], axis=-1).reshape(*shape)


def _stack(tensors, axis=-1):
    np = get_array_module()
    data = np.stack([t.data for t in tensors], axis=axis)
    result = Tensor(data)
    result._prev = tuple(tensors)

    def _backward():
        grads = np.split(result.grad, len(tensors), axis=axis)
        for t, g in zip(tensors, grads):
            t.grad += np.squeeze(g, axis=axis)

    result._op = _backward
    return result
