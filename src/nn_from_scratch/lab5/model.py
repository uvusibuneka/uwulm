from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module
from .nn import (
    GELU,
    Dropout,
    LayerNorm,
    Sequential,
    TokenEmbedding,
    TransformerBlock,
)


class ToxicTransformer(Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        n_layers: int = 4,
        max_len: int = 48,
        dropout: float = 0.04,
        feature_dim: int = 0,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.encoded_dim = d_model * 2 * (n_layers + 1) + feature_dim

        self.embed = Sequential(
            TokenEmbedding(vocab_size, d_model),
            Dropout(dropout),
        )
        self.blocks = Sequential(*[
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_rope=True,
                max_len=max_len,
            )
            for _ in range(n_layers)
        ])

        self.norm = LayerNorm(d_model)
        self.attn_pool_score = Linear(d_model, 1)
        self.classifier = Sequential(
            Linear(self.encoded_dim, d_model),
            GELU(),
            Dropout(dropout),
            Linear(d_model, 2),
        )

    def encode(self, idx, text_features=None):
        np = get_array_module()
        idx = np.asarray(idx)
        positions = np.arange(idx.shape[1])

        x = self.embed(idx)
        states = [x]
        for block in self.blocks.layers:
            x = block(x, positions=positions)
            states.append(x)
        states[-1] = self.norm(states[-1])

        x = Tensor.concatenate(
            [self._pool_state(state, idx) for state in states],
            axis=1,
        )
        if self.feature_dim > 0:
            if text_features is None:
                raise ValueError("text_features must be passed when feature_dim > 0")
            x = Tensor.concatenate([x, Tensor(text_features)], axis=1)
        return x

    def forward(self, idx, text_features=None):
        return self.classifier(self.encode(idx, text_features))

    def _pool_state(self, x, idx):
        np = get_array_module()
        mask = (idx != 0)[:, :, None]
        mask_t = Tensor(mask.astype(float))
        summed = (x * mask_t).sum(axis=1)
        counts = mask_t.sum(axis=1)
        mean = summed / (counts + Tensor(1e-9))
        neg_inf = Tensor(np.where(mask, 0.0, -1e9))
        maximum = (x + neg_inf).max(axis=1)
        return Tensor.concatenate([mean, maximum], axis=1)
