from .layers import Module
import numpy as np
from .autograd import Tensor
from ..data.positional_encoding import PositionalEncoding, RoPE
from ..data.positional_encoding import PositionalEncoding, RoPE
from uwulm.training.backend import get_array_module


class Linear(Module):
    def __init__(self, in_features: int, out_features: int):
        np = get_array_module()
        self.input = in_features
        self.output = out_features
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.bias = Tensor(data=np.zeros((1, out_features)))
        self.W = Tensor(data=np.random.uniform(-limit, limit, size=(out_features, in_features)))

    def forward(self, x):
        return x @ self.W.transpose(1, 0) + self.bias


class Sigmoid(Module):
    def __init__(self, in_features: int):
        self.input = in_features

    def forward(self, x):
        ones = Tensor(1.0)
        return ones / (ones + (-x).exp())


class ReLU(Module):
    def forward(self, x):
        np = get_array_module()
        result = Tensor(np.maximum(x.data, 0))
        result._prev = (x,)

        def _backward():
            x.grad += (x.data > 0) * result.grad

        result._op = _backward
        return result


class GELU(Module):
    def forward(self, x):
        np = get_array_module()
        c = np.sqrt(2.0 / np.pi)
        inner = (x + Tensor(0.044715) * (x ** 3)) * Tensor(c)
        return (x * (Tensor(1.0) + inner.tanh())) * Tensor(0.5)


class Conv2d(Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        self._kernel_weights = Tensor(
            2 * np.random.rand(kernel_size, kernel_size) - 1
        )

        self.bias = Tensor([2 * np.random.rand() - 1])

    def forward(self, x: Tensor):
        k = self.kernel_size
        s = self.stride
        p = self.padding

        if p:
            x = x.pad(p)

        batch, h, w = x.data.shape

        oh = (h - k) // s + 1
        ow = (w - k) // s + 1

        batch_idx = np.arange(batch)[:, None, None, None, None]

        rows = (
            np.arange(oh)[None, :, None, None, None] * s
            + np.arange(k)[None, None, None, :, None]
        )

        cols = (
            np.arange(ow)[None, None, :, None, None] * s
            + np.arange(k)[None, None, None, None, :]
        )

        patches = x[batch_idx, rows, cols]

        patches = patches.reshape(batch * oh * ow, k * k)
        kernel = self._kernel_weights.reshape(k * k, 1)

        out = patches @ kernel

        return out.reshape(batch, oh, ow) + self.bias


class MaxPool2d(Module):
    def __init__(self, kernel_size: int, stride: int = None):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size

    def forward(self, x: Tensor):
        k = self.kernel_size
        s = self.stride

        batch, h, w = x.data.shape

        oh = (h - k) // s + 1
        ow = (w - k) // s + 1

        batch_idx = np.arange(batch)[:, None, None, None, None]

        rows = (
            np.arange(oh)[None, :, None, None, None] * s
            + np.arange(k)[None, None, None, :, None]
        )

        cols = (
            np.arange(ow)[None, None, :, None, None] * s
            + np.arange(k)[None, None, None, None, :]
        )

        patches = x[batch_idx, rows, cols]

        patches = patches.reshape(batch, oh * ow, k * k)

        out = patches.max(axis=2)

        return out.reshape(batch, oh, ow)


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
        for l in self.layers:
            x = l(x)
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
    ):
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
        h = self.attn_layer(h, positions=positions)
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


class ToxicTransformer(Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        n_layers: int = 4,
        max_len: int = 256,
        n_classes: int = 2,
        dropout: float = 0.1,
        pad_id: int = 0,
        pooling: str = "mean",
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.max_len = max_len
        self.n_classes = n_classes
        self.dropout_p = dropout
        self.pad_id = pad_id
        self.pooling = pooling

        self.embed = Sequential(
            TokenEmbedding(vocab_size, d_model),
            PositionalEncoding(d_model, max_len),
            Dropout(dropout),
        )

        self.blocks = Sequential(*[
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.norm = LayerNorm(d_model)

        self.classifier = Sequential(
            Linear(d_model, d_model),
            GELU(),
            Dropout(dropout),
            Linear(d_model, n_classes),
        )

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks.layers:
            x = block(x)
        x = self.norm(x)

        if self.pooling == "mean":
            x = self._masked_mean(x, idx)
        elif self.pooling == "max":
            x = self._masked_max(x, idx)
        elif self.pooling == "cls":
            x = x[:, 0]
        else:
            raise ValueError(f"unknown pooling: {self.pooling}")

        return self.classifier(x)

    def _masked_mean(self, x, idx):
        mask = (idx != self.pad_id).astype(float)[:, :, None]
        mask_t = Tensor(mask)
        summed = (x * mask_t).sum(axis=1)
        counts = mask_t.sum(axis=1)
        return summed / (counts + Tensor(1e-9))

    def _masked_max(self, x, idx):
        mask = (idx != self.pad_id)[:, :, None]
        neg = Tensor(np.where(mask, 0.0, -1e9))
        return (x + neg).max(axis=1)


class CrossEntropyLoss:
    def __init__(self):
        self.result = None

    def forward(self, logits: Tensor, target: np.ndarray) -> Tensor:
        rows = np.arange(logits.data.shape[0])
        max_logits = logits.max(axis=1, keepdims=True)
        shifted = logits - max_logits
        correct_logits = shifted[(rows, target)]
        log_sum_exp = shifted.exp().sum(axis=1).log()
        self.result = (-correct_logits + log_sum_exp).mean()
        return self.result

    def backward(self):
        self.result.backward()

    def __call__(self, logits, target):
        return self.forward(logits, target)
    
