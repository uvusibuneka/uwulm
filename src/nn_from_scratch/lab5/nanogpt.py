import numpy as np

from ..core.autograd import Tensor
from ..core.layers import Module


class NanoGPT(Module):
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
