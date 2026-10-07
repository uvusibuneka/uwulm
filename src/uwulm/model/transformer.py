from ..training.layers import Module
from ..training.components import (
    Linear, 
    Sigmoid, 
    Conv2d, 
    MaxPool2d,
    LayerNorm,
    Dropout,
    SoftMax,
    ReLU,
    GELU,
    Sequential,
    Residual,
    FFN,
    MultiheadAttention,
    TransformerBlock,
    BidirectionalTransformerBlock,
    TokenEmbedding,
)
from ..training.autograd import Tensor
from ..training.backend import get_array_module
from ..data.positional_encoding import PositionalEncoding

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
        use_rope: bool = True,
        rope_base: float = 10000.0,
        pad_id: int = 0,
        pooling: str = "mean",
        jk: str = "none",
        feature_dim: int = 0,
        attention_mode: str = "standard",
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.max_len = max_len
        self.n_classes = n_classes
        self.dropout_p = dropout
        self.use_rope = use_rope
        self.pad_id = pad_id
        self.pooling = pooling
        self.jk = jk
        self.feature_dim = feature_dim
        self.attention_mode = attention_mode

        embed_layers = [TokenEmbedding(vocab_size, d_model)]
        if not use_rope:
            embed_layers.append(PositionalEncoding(d_model, max_len))
        embed_layers.append(Dropout(dropout))
        self.embed = Sequential(*embed_layers)

        if attention_mode == "standard":
            block_cls = TransformerBlock
        elif attention_mode == "bidirectional":
            block_cls = BidirectionalTransformerBlock
        else:
            raise ValueError(f"unknown attention_mode: {attention_mode}")

        self.blocks = Sequential(*[
            block_cls(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_rope=use_rope,
                rope_base=rope_base,
                max_len=max_len,
            )
            for _ in range(n_layers)
        ])

        self.norm = LayerNorm(d_model)
        self.attn_pool_score = Linear(d_model, 1)

        pooled_dim = d_model
        if pooling == "meanmax":
            pooled_dim = d_model * 2
        if jk == "concat":
            pooled_dim *= (n_layers + 1)
        pooled_dim += feature_dim
        self.encoded_dim = pooled_dim

        self.classifier = Sequential(
            Linear(pooled_dim, d_model),
            GELU(),
            Dropout(dropout),
            Linear(d_model, n_classes),
        )

    def encode(self, idx, text_features=None):
        np = get_array_module()
        idx = np.asarray(idx)
        positions = None
        if self.use_rope:
            positions = np.arange(idx.shape[1])

        x = self.embed(idx)
        states = [x]

        for block in self.blocks.layers:
            x = block(x, positions=positions)
            states.append(x)

        states[-1] = self.norm(states[-1])

        if self.jk == "concat":
            pooled_states = [self._pool_state(state, idx) for state in states]
            x = Tensor.concatenate(pooled_states, axis=1)
        elif self.jk == "none":
            x = self._pool_state(states[-1], idx)
        else:
            raise ValueError(f"unknown jk mode: {self.jk}")

        if self.feature_dim > 0:
            if text_features is None:
                raise ValueError("text_features must be passed when feature_dim > 0")
            x = Tensor.concatenate([x, Tensor(text_features)], axis=1)

        return x

    def forward(self, idx, text_features=None):
        return self.classifier(self.encode(idx, text_features))

    def _pool_state(self, x, idx):
        if self.pooling == "mean":
            return self._masked_mean(x, idx)
        if self.pooling == "cls":
            return self._take_first(x)
        if self.pooling == "max":
            return self._masked_max(x, idx)
        if self.pooling == "attn":
            return self._attention_pool(x, idx)
        if self.pooling == "meanmax":
            return Tensor.concatenate([self._masked_mean(x, idx), self._masked_max(x, idx)], axis=1)
        raise ValueError(f"unknown pooling: {self.pooling}")

    def _masked_mean(self, x, idx):
        np = get_array_module()
        mask = (idx != self.pad_id).astype(float)
        mask = mask[:, :, None]
        mask_t = Tensor(mask)
        summed = (x * mask_t).sum(axis=1)
        counts = mask_t.sum(axis=1)
        return summed / (counts + Tensor(1e-9))

    def _masked_max(self, x, idx):
        np = get_array_module()
        mask = (idx != self.pad_id)
        mask = mask[:, :, None]
        neg_inf = Tensor(np.where(mask, 0.0, -1e9))
        x = x + neg_inf
        return x.max(axis=1)

    def _take_first(self, x):
        return x[:, 0]

    def _attention_pool(self, x, idx):
        np = get_array_module()
        mask = (idx != self.pad_id).astype(float)[:, :, None]
        mask_t = Tensor(mask)
        scores = self.attn_pool_score(x)
        scores = scores.masked_fill(mask == 0.0, -1e9)
        shifted = scores - scores.max(axis=1, keepdims=True)
        weights = shifted.exp() * mask_t
        weights = weights / (weights.sum(axis=1, keepdims=True) + Tensor(1e-9))
        return (x * weights).sum(axis=1)
    
