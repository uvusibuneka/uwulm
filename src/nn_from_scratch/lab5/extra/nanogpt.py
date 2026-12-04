"""NanoGPT: next-token prediction.

NanoGPTMLP — старый MLP-baseline (оставлен как он был).
NanoGPT     — настоящий декодер-трансформер на блоках lab5.nn:
              token embedding -> RoPE + causal attention blocks -> LayerNorm
              -> lm_head (связан с эмбеддингом, если tie_weights).
"""

import numpy as np

from ...core.autograd import Tensor
from ...core.backend import get_array_module
from ...core.layers import Module
from ..nn import (
    LayerNorm,
    Sequential,
    TokenEmbedding,
    TransformerBlock,
)


class NanoGPTMLP(Module):
    """Minimal MLP baseline for next-token prediction (not a transformer)."""

    def __init__(self, d_model, context_length, vocab_size):
        super().__init__()
        self.context_length = context_length
        self.vocab_size = vocab_size
        input_size = context_length * vocab_size
        self.w1 = Tensor(np.random.randn(input_size, d_model) * 0.01)
        self.b1 = Tensor(np.zeros(d_model))
        self.w2 = Tensor(np.random.randn(d_model, vocab_size) * 0.01)
        self.b2 = Tensor(np.zeros(vocab_size))

    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape
        if seq_length > self.context_length:
            raise ValueError("Sequence context is too long")
        one_hot = np.eye(self.vocab_size)[input_ids]
        x = Tensor(one_hot.reshape(batch_size, seq_length * self.vocab_size))
        x = x @ self.w1 + self.b1
        x = x * x
        x = x @ self.w2 + self.b2
        return x

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]


class NanoGPT(Module):
    """Декодер-трансформер: next-token prediction на всех позициях.

    forward([B, T]) -> logits [B, T, V]; позиция t предсказывает токен t+1
    (autoregressive, причинное внимание). Модель без паддинга: если окно
    короче T, используйте pad-токен — обучение должно идти маскированной
    частью (см. pretrain_lm.py).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 384,
        context_length: int = 64,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        tie_weights: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.context_length = context_length
        self.tie_weights = tie_weights

        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.blocks = Sequential(*[
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_rope=True,
                rope_base=rope_base,
                max_len=context_length,
                causal=True,
            )
            for _ in range(n_layers)
        ])
        self.norm = LayerNorm(d_model)
        if not tie_weights:
            self.lm_head = Tensor(
                np.random.randn(d_model, vocab_size) * 0.02
            )

    def forward(self, input_ids):
        xp = get_array_module()
        input_ids = xp.asarray(input_ids)
        h = self.embedding(input_ids)
        positions = xp.arange(input_ids.shape[1])
        for block in self.blocks.layers:
            h = block(h, positions=positions)
        h = self.norm(h)
        if self.tie_weights:
            return h @ self.embedding.W.transpose(1, 0)
        return h @ self.lm_head

    def load_from(self, other: "NanoGPT") -> None:
        """Копирование весов из другой архитектурно идентичной модели."""
        for target, source in zip(self.parameters(), other.parameters()):
            target.data[...] = source.data
