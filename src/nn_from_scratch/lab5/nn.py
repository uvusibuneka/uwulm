import numpy as np

from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module, Sigmoid


class RoPE:
    def __init__(self, d_head, base=10000.0, max_len=4096):
        np = get_array_module()
        self.d_head = d_head

        i = np.arange(0, d_head, 2, dtype=float)
        inv_freq = base ** (-i / d_head)
        angles = np.arange(max_len)[:, None] * inv_freq[None, :]
        self._cos = np.cos(angles).astype(np.float32)
        self._sin = np.sin(angles).astype(np.float32)

    def apply(self, x):
        shape = x.data.shape
        length = shape[-2]
        cos = self._cos[:length]
        sin = self._sin[:length]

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


class RMSNorm(Module):
    def __init__(self, d_model, eps=1e-6):
        self.eps = eps
        self.gamma = Tensor(get_array_module().ones(d_model, dtype=np.float32))

    def forward(self, x):
        return x * self.gamma / ((x * x).mean(axis=-1, keepdims=True) + Tensor(self.eps)) ** 0.5


class SiLU(Module):
    def forward(self, x):
        return x * Sigmoid(x.data.shape[-1])(x)


class SwiGLU(Module):
    def __init__(self, d_model, d_ff):
        self.act = SiLU()
        self.gate = Linear(d_model, d_ff, bias=False)
        self.up = Linear(d_model, d_ff, bias=False)
        self.down = Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class SoftMax(Module):
    def forward(self, x):
        m = x.max(axis=-1, keepdims=True)
        e = (x - m).exp()
        return e / e.sum(axis=-1, keepdims=True)


class Dropout(Module):
    def __init__(self, p=0.1):
        self.p = p
        self.training = True

    def forward(self, x):
        np = get_array_module()
        if not self.training or self.p == 0:
            return x
        mask = ((np.random.rand(*x.data.shape) > self.p) / (1 - self.p)).astype(np.float32)
        return x * Tensor(mask)


class MultiheadAttention(Module):
    def __init__(self, d_model, n_heads=4):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.Wq = Linear(d_model, d_model)
        self.Wk = Linear(d_model, d_model)
        self.Wv = Linear(d_model, d_model)
        self.Wo = Linear(d_model, d_model)
        self.softmax = SoftMax()
        self.rope = RoPE(self.d_head, max_len=256)

    def forward(self, x, padding_mask):
        np = get_array_module()
        B, T, D = x.data.shape
        H = self.n_heads
        dh = self.d_head

        Q = self.Wq(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        K = self.Wk(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        V = self.Wv(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        Q, K = self.rope.apply(Q), self.rope.apply(K)

        scores = Q @ K.transpose(0, 1, 3, 2)
        scores = scores * Tensor(1.0 / np.sqrt(dh))

        scores = scores.masked_fill(padding_mask[:, None, None, :], -1e9)

        attn = self.softmax(scores)
        out = attn @ V
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.Wo(out)


class TokenEmbedding(Module):
    def __init__(self, vocab_size, d_model):
        np = get_array_module()
        weights = np.random.normal(0.0, 1.0 / np.sqrt(d_model), size=(vocab_size, d_model)).astype(
            np.float32
        )
        weights[0] = 0.0
        self.W = Tensor(weights)

    def forward(self, idx):
        return self.W[idx]
