import math

import numpy as np

from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module


class PositionalEncoding(Module):
    def __init__(self, d_model, max_len=5000, base=10000.0):
        np = get_array_module()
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


class GELU(Module):
    def forward(self, x):
        np = get_array_module()
        c = np.sqrt(2.0 / np.pi)
        inner = (x + Tensor(0.044715) * (x ** 3)) * Tensor(c)
        return (x * (Tensor(1.0) + inner.tanh())) * Tensor(0.5)


class LayerNorm(Module):
    def __init__(self, d_model, eps=1e-5):
        self.eps = eps
        self.gamma = Tensor(np.ones(d_model))
        self.beta = Tensor(np.zeros(d_model))

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        xc = x - mean
        var = (xc * xc).mean(axis=-1, keepdims=True)
        std = (var + Tensor(self.eps)) ** 0.5
        return xc / std * self.gamma + self.beta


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
        mask = (np.random.rand(*x.data.shape) > self.p) / (1 - self.p)
        return x * Tensor(mask)


class FFN(Module):
    def __init__(self, d_model, d_ff):
        self.fc1 = Linear(d_model, d_ff)
        self.act = GELU()
        self.fc2 = Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MultiheadAttention(Module):
    def __init__(self, d_model, n_heads, use_rope=False, rope_base=10000.0, max_len=4096):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.Wq = Linear(d_model, d_model)
        self.Wk = Linear(d_model, d_model)
        self.Wv = Linear(d_model, d_model)
        self.Wo = Linear(d_model, d_model)
        self.softmax = SoftMax()
        self.rope = RoPE(self.d_head, base=rope_base, max_len=max_len) if use_rope else None

    def forward(self, x, causal=False, positions=None):
        np = get_array_module()
        B, T, D = x.data.shape
        H = self.n_heads
        dh = self.d_head

        Q = self.Wq(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        K = self.Wk(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        V = self.Wv(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        if self.rope is not None:
            Q = self.rope.apply(Q, positions)
            K = self.rope.apply(K, positions)

        scores = Q @ K.transpose(0, 1, 3, 2)
        scores = scores * Tensor(1.0 / np.sqrt(dh))

        if causal:
            mask = np.triu(np.ones((T, T)), k=1).astype(bool)
            scores = scores.masked_fill(mask[None, None, :, :], -1e9)

        attn = self.softmax(scores)
        out = attn @ V
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.Wo(out)


class Residual(Module):
    def __init__(self, fn, norm=None, dropout=None):
        self.fn = fn
        self.norm = norm
        self.dropout = dropout

    def forward(self, x):
        h = x
        if self.norm is not None:
            h = self.norm(h)
        h = self.fn(h)
        if self.dropout is not None:
            h = self.dropout(h)
        return x + h


class Sequential(Module):
    def __init__(self, *layers):
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = layers[0]
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransformerBlock(Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout=0.1,
        use_rope=False,
        rope_base=10000.0,
        max_len=4096,
        causal=False,
    ):
        self.causal = causal
        self.attn_layer = MultiheadAttention(
            d_model,
            n_heads,
            use_rope=use_rope,
            rope_base=rope_base,
            max_len=max_len,
        )
        self.attn_norm = LayerNorm(d_model)
        self.attn_dropout = Dropout(dropout)
        self.ffn = Residual(
            fn=FFN(d_model, d_ff),
            norm=LayerNorm(d_model),
            dropout=Dropout(dropout),
        )

    def forward(self, x, positions=None):
        h = self.attn_norm(x)
        h = self.attn_layer(h, causal=self.causal, positions=positions)
        h = self.attn_dropout(h)
        x = x + h
        x = self.ffn(x)
        return x


class BidirectionalTransformerBlock(Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout=0.1,
        use_rope=False,
        rope_base=10000.0,
        max_len=4096,
    ):
        self.forward_attn = MultiheadAttention(
            d_model,
            n_heads,
            use_rope=use_rope,
            rope_base=rope_base,
            max_len=max_len,
        )
        self.backward_attn = MultiheadAttention(
            d_model,
            n_heads,
            use_rope=use_rope,
            rope_base=rope_base,
            max_len=max_len,
        )
        self.fuse = Linear(d_model * 2, d_model)
        self.attn_norm = LayerNorm(d_model)
        self.attn_dropout = Dropout(dropout)
        self.ffn = Residual(
            fn=FFN(d_model, d_ff),
            norm=LayerNorm(d_model),
            dropout=Dropout(dropout),
        )

    def forward(self, x, positions=None):
        h = self.attn_norm(x)
        forward = self.forward_attn(h, causal=True, positions=positions)
        reversed_h = h[:, ::-1, :]
        reversed_positions = positions[::-1] if positions is not None else None
        backward = self.backward_attn(reversed_h, causal=True, positions=reversed_positions)
        backward = backward[:, ::-1, :]
        h = self.fuse(Tensor.concatenate([forward, backward], axis=-1))
        h = self.attn_dropout(h)
        x = x + h
        x = self.ffn(x)
        return x


class TokenEmbedding(Module):
    def __init__(self, vocab_size, d_model):
        np = get_array_module()
        weights = np.random.normal(0.0, 1.0 / np.sqrt(d_model), size=(vocab_size, d_model))
        weights[0] = 0.0
        self.W = Tensor(weights)

    def forward(self, idx):
        return self.W[idx]
