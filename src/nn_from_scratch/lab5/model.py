from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module
from .nn import Dropout, MultiheadAttention, RMSNorm, SoftMax, SwiGLU, TokenEmbedding


class Experts(Module):
    def __init__(self, width, hidden):
        self.router = Linear(width, 4, bias=False)
        self.shared = SwiGLU(width, hidden)
        self.experts = [SwiGLU(width, hidden) for _ in range(4)]
        self.softmax = SoftMax()

    def forward(self, x, mask):
        xp = get_array_module()
        flat = x.reshape(-1, x.data.shape[-1])
        idx = xp.flatnonzero(mask.reshape(-1))
        real = flat[idx]
        scores = self.router(real)
        probabilities = self.softmax(scores)
        chosen = xp.argsort(-scores.data, axis=1)[:, :2]
        rows = xp.arange(len(idx))[:, None]
        weights = self.softmax(scores[rows, chosen])
        routed = self.shared(real)

        for expert_id, expert in enumerate(self.experts):
            row, slot = xp.where(chosen == expert_id)
            if row.size:
                output = expert(real[row]) * weights[row, slot].reshape(-1, 1)
                routed = routed.scatter_add(row, output)

        fractions = xp.bincount(chosen.reshape(-1), minlength=4) / chosen.size
        balance = (
            probabilities.mean(axis=0) * Tensor(fractions.astype(xp.float32))
        ).sum() * Tensor(4.0)

        output = Tensor(xp.zeros_like(flat.data)).scatter_add(idx, routed)
        return output.reshape(*x.data.shape), balance


class Block(Module):
    def __init__(self, width, sparse):
        self.attention = MultiheadAttention(width)
        self.attn_norm = RMSNorm(width)
        self.ffn_norm = RMSNorm(width)
        self.ffn = Experts(width, width * 2) if sparse else SwiGLU(width, width * 4)
        self.dropout = Dropout(0.15)
        self.sparse = sparse

    def forward(self, x, mask):
        x = x + self.dropout(self.attention(self.attn_norm(x), padding_mask=~mask))
        h = self.ffn_norm(x)

        if self.sparse:
            h, balance = self.ffn(h, mask)
        else:
            h, balance = self.ffn(h), Tensor(0.0)

        return x + self.dropout(h), balance


class ToxicTransformer(Module):
    def __init__(self, vocab_size, width, feature_dim):
        self.embedding = TokenEmbedding(vocab_size, width)
        self.blocks = [Block(width, False), Block(width, True)]
        self.norm = RMSNorm(width)
        self.dropout = Dropout(0.15)
        self.hidden = Linear(width * 6 + feature_dim, width)
        self.output = Linear(width, 2)
        xp = get_array_module()
        for parameter in self.parameters():
            parameter.data = parameter.data.astype(xp.float32)

    def forward(self, ids, features):
        xp = get_array_module()
        mask = ids != 0
        mask_t = Tensor(mask[:, :, None].astype(xp.float32))
        counts = mask_t.sum(axis=1)
        x = self.dropout(self.embedding(ids))
        states = [x]
        balance = Tensor(0.0)

        for block in self.blocks:
            x, aux = block(x, mask)
            balance = balance + aux
            states.append(x)

        states[-1] = self.norm(states[-1])
        pooled = [
            Tensor.concatenate(
                [
                    (state * mask_t).sum(axis=1) / counts,
                    state.masked_fill(~mask[:, :, None], -1e9).max(axis=1),
                ],
                axis=1,
            )
            for state in states
        ]
        h = self.hidden(Tensor.concatenate([*pooled, Tensor(features)], axis=1)).tanh()

        return self.output(self.dropout(h)), balance

    def muon_parameters(self):
        return [
            parameter
            for block in self.blocks
            for parameter in block.parameters()
            if parameter.data.ndim == 2
            and min(parameter.data.shape) > 1
            and (not block.sparse or parameter is not block.ffn.router.W)
        ]
