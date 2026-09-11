import numpy as np

from uwulm.training.layers import Module
from uwulm.training.autograd import Tensor

# from uwulm.training.components import (
#     TransformerBlock,
#     Linear,
#     Dropout,
#     TokenEmbedding,
#     PositionalEmbedding,
#     LayerNorm
# )


class NanoGPT(Module):
    def __init__(
        self,
        d_model,
        context_length,
        vocab_size,
        transformer_blocks: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()

        self.context_length = context_length
        self.vocab_size = vocab_size

        input_size = context_length * vocab_size

        self.w1 = Tensor(
            np.random.randn(input_size, d_model) * 0.01
        )
        self.b1 = Tensor(
            np.zeros(d_model)
        )

        self.w2 = Tensor(
            np.random.randn(d_model, vocab_size) * 0.01
        )
        self.b2 = Tensor(
            np.zeros(vocab_size)
        )

        # self.token_emb = TokenEmbedding(
        #     d_model=d_model,
        #     vocab_size=vocab_size
        # )
        #
        # self.pos_emb = PositionalEmbedding(
        #     d_model=d_model,
        #     context_length=context_length
        # )
        #
        # layers = []
        # layers.append(Dropout(dropout))
        #
        # for _ in range(transformer_blocks):
        #     layers.append(
        #         TransformerBlock(
        #             d_model=d_model
        #         )
        #     )
        #
        # layers.append(
        #     LayerNorm(
        #         d_model=d_model
        #     )
        # )
        #
        # layers.append(
        #     Linear(
        #         in_features=d_model,
        #         out_features=vocab_size
        #     )
        # )
        #
        # self.layers = layers

    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape

        if seq_length > self.context_length:
            raise ValueError(
                "Sequence context is too long"
            )

        one_hot = np.eye(self.vocab_size)[input_ids]

        x = one_hot.reshape(
            batch_size,
            seq_length * self.vocab_size
        )

        x = Tensor(x)

        x = x @ self.w1 + self.b1
        x = x * x
        x = x @ self.w2 + self.b2

        return x

        # _, seq_length = input_ids.shape
        #
        # if seq_length > self.context_length:
        #     raise ValueError(
        #         "Sequence context is too long"
        #     )
        #
        # positions = np.arange(seq_length)
        #
        # tokens_emb = self.token_emb(input_ids)
        # pos_emb = self.pos_emb(positions)
        #
        # x = tokens_emb + pos_emb
        #
        # for l in self.layers:
        #     x = l(x)
        #
        # return x

    def parameters(self):
        return [
            self.w1,
            self.b1,
            self.w2,
            self.b2,
        ]
    