


import numpy as np

from ...core.autograd import Tensor
from ...core.backend import get_array_module, to_numpy
from ...core.layers import Linear, Module
from ..nn import FFN, RMSNorm, RoPE, SoftMax, TokenEmbedding


class LinearAttention(Module):


    def __init__(self, d_model, n_heads, n_kv_heads, d_head, d_latent=None):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_head
        self.groups = n_heads // n_kv_heads
        self.d_latent = d_latent or max(d_head * n_kv_heads, d_model // 2)

        self.Wq = Linear(d_model, self.d_latent, bias=False)

        self.Wo = Linear(self.d_latent, d_model, bias=False)

    def _phi(self, x):

        return x.exp()

    def forward(self, x, causal=True, positions=None):
        xp = get_array_module()
        B, T, _ = x.data.shape
        H, G, dh = self.n_heads, self.groups, self.d_head
        dc = self.d_latent


        c = x

        Q = self.Wq(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        K = c.reshape(B, T, self.n_kv_heads, dh).transpose(0, 2, 1, 3)
        V = c.reshape(B, T, self.n_kv_heads, dh).transpose(0, 2, 1, 3)


        head_map = xp.repeat(xp.arange(self.n_kv_heads), G)
        K = K[:, head_map]
        V = V[:, head_map]


        Q_phi = self._phi(Q)
        K_phi = self._phi(K)


        S = K_phi.transpose(0, 1, 3, 2) @ V

        Z = K_phi.transpose(0, 1, 3, 2) @ Tensor(xp.ones((B, H, T, 1)))


        num = Q_phi @ S

        den = Q_phi @ Z

        out = num / (den + Tensor(1e-8))
        out = out.transpose(0, 2, 1, 3).reshape(B, T, H * dh)
        return self.Wo(out)

    def from_teacher(self, teacher_attn):


        xp = get_array_module()

        Wq_t = xp.asarray(teacher_attn.Wq.W.data)
        W_uk_t = xp.asarray(teacher_attn.W_uk.W.data)
        W_uv_t = xp.asarray(teacher_attn.W_uv.W.data)
        Wo_t = xp.asarray(teacher_attn.Wo.W.data)


        Wq_absorb = Wq_t.T @ W_uk_t

        Wo_absorb = W_uv_t @ Wo_t


        self.Wq.W.data[...] = xp.asarray(Wq_absorb, dtype=self.Wq.W.data.dtype)
        self.Wo.W.data[...] = xp.asarray(Wo_absorb, dtype=self.Wo.W.data.dtype)
        print(f"  MLA-абсорбция: Wq_absorb {Wq_absorb.shape}, Wo_absorb {Wo_absorb.shape}",
              flush=True)


class GroupedQueryMLA(Module):


    def __init__(self, d_model, n_heads, n_kv_heads, d_head,
                 d_latent=None, use_rope=True, rope_base=10000.0,
                 max_len=4096):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_head
        self.groups = n_heads // n_kv_heads

        self.d_latent = d_latent or max(d_head * n_kv_heads, d_model // 2)

        self.Wq = Linear(d_model, n_heads * d_head, bias=False)

        self.W_down = Linear(d_model, self.d_latent, bias=False)
        self.W_uk = Linear(self.d_latent, n_kv_heads * d_head, bias=False)
        self.W_uv = Linear(self.d_latent, n_kv_heads * d_head, bias=False)
        self.Wo = Linear(n_heads * d_head, d_model, bias=False)
        self.softmax = SoftMax()
        self.rope = RoPE(d_head, base=rope_base, max_len=max_len) if use_rope else None

    def forward(self, x, causal=True, positions=None):
        xp = get_array_module()
        B, T, _ = x.data.shape
        H, G, dh = self.n_heads, self.groups, self.d_head


        Q = self.Wq(x).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        c = self.W_down(x)

        K = self.W_uk(c).reshape(B, T, self.n_kv_heads, dh).transpose(0, 2, 1, 3)
        V = self.W_uv(c).reshape(B, T, self.n_kv_heads, dh).transpose(0, 2, 1, 3)

        if self.rope is not None:
            Q = self.rope.apply(Q, positions)
            K = self.rope.apply(K, positions)


        head_map = xp.repeat(xp.arange(self.n_kv_heads), G)
        K = K[:, head_map]
        V = V[:, head_map]

        scores = Q @ K.transpose(0, 1, 3, 2)
        scores = scores * Tensor(1.0 / np.sqrt(dh))
        if causal:
            mask = np.triu(np.ones((T, T)), k=1).astype(bool)
            scores = scores.masked_fill(mask[None, None, :, :], -1e9)
        attn = self.softmax(scores)
        out = attn @ V
        out = out.transpose(0, 2, 1, 3).reshape(B, T, H * dh)
        return self.Wo(out)


class _Dropout(Module):
    def __init__(self, p=0.1):
        super().__init__()
        self.p = p

    def forward(self, x):
        xp = get_array_module()
        if not self.training or self.p == 0:
            return x
        mask = (xp.random.rand(*x.data.shape) > self.p) / (1 - self.p)
        return x * Tensor(mask)


def _dense_block(d_model, n_heads, d_ff, dropout, rope_base, max_len):
    from ..nn import TransformerBlock
    return TransformerBlock(
        d_model=d_model, n_heads=n_heads, d_ff=d_ff,
        dropout=dropout, use_rope=True, rope_base=rope_base,
        max_len=max_len, causal=True,
    )


class _GQADenseBlock(Module):


    def __init__(self, d_model, n_heads, n_kv_heads, d_head, d_ff, dropout,
                 rope_base, max_len, d_latent=None):
        super().__init__()
        self.attn = GroupedQueryMLA(
            d_model, n_heads, n_kv_heads, d_head, d_latent=d_latent,
            use_rope=True, rope_base=rope_base, max_len=max_len,
        )
        self.attn_norm = RMSNorm(d_model)
        self.attn_dropout = _Dropout(dropout)
        self.ffn = FFN(d_model, d_ff)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn_dropout = _Dropout(dropout)

    def forward(self, x, positions=None):
        h = self.attn_norm(x)
        h = self.attn(h, causal=True, positions=positions)
        h = self.attn_dropout(h)
        x = x + h
        h = self.ffn_norm(x)
        h = self.ffn(h)
        h = self.ffn_dropout(h)
        return x + h


class MoEBlock(Module):


    def __init__(self, d_model, n_heads, d_ff, n_experts=8, top_k=2,
                 dropout=0.0, rope_base=10000.0, max_len=4096,
                 n_kv_heads=None, d_latent=None):
        if n_kv_heads is None:
            n_kv_heads = max(1, n_heads // 2)
        d_head = d_model // n_heads
        self.attn_layer = GroupedQueryMLA(
            d_model, n_heads, n_kv_heads, d_head, d_latent=d_latent,
            use_rope=True, rope_base=rope_base, max_len=max_len,
        )
        self.attn_norm = RMSNorm(d_model)
        self.attn_dropout = _Dropout(dropout)
        self.ffn_norm = RMSNorm(d_model)
        self.shared_expert = FFN(d_model, d_ff)
        limit = np.sqrt(6.0 / (d_model + n_experts))
        self.router_W = Tensor(
            np.random.uniform(-limit, limit, (n_experts, d_model)).astype(np.float32)
        )
        self.experts = [FFN(d_model, d_ff) for _ in range(n_experts)]
        self.top_k = top_k
        self.n_experts = n_experts
        self.aux_loss = None

    def forward(self, x, positions=None):
        xp = get_array_module()
        h = self.attn_norm(x)
        h = self.attn_layer(h, causal=True, positions=positions)
        h = self.attn_dropout(h)
        x = x + h

        h = self.ffn_norm(x)
        B, T, D = h.data.shape

        logits = h @ self.router_W.transpose(1, 0)
        m = logits.max(axis=-1, keepdims=True)
        e = (logits - m).exp()
        weights = e / e.sum(axis=-1, keepdims=True)

        k = min(self.top_k, self.n_experts)
        top_ids = xp.argsort(-weights.data, axis=-1)[..., :k].reshape(B * T, k)
        flat_h = h.reshape(B * T, D)
        flat_scores = logits.reshape(B * T, self.n_experts)
        selected = flat_scores[xp.arange(B * T)[:, None], top_ids]
        flat_w = SoftMax()(selected)
        out = self.shared_expert(flat_h)
        for expert_id, expert in enumerate(self.experts):
            row, slot = xp.where(top_ids == expert_id)
            if row.size:
                part = expert(flat_h[row]) * flat_w[row, slot].reshape(-1, 1)
                out = out.scatter_add(row, part)
        x = x + out.reshape(B, T, D)
        fractions = xp.bincount(top_ids.reshape(-1), minlength=self.n_experts) / top_ids.size
        self.aux_loss = (weights.mean(axis=0).mean(axis=0) * Tensor(fractions.astype(xp.float32))).sum() * Tensor(float(self.n_experts))
        return x


class MTPHead(Module):


    def __init__(self, d_model, vocab_size):
        self.norm = RMSNorm(d_model)
        self.proj = Linear(d_model, d_model, bias=False)

    def forward(self, h, embed_w):
        z = self.proj(self.norm(h))
        return z @ embed_w.transpose(1, 0)


class MoEGPT(Module):


    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 1536,
        context_length: int = 256,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        n_experts: int = 8,
        top_k: int = 2,
        decoder_sparse_step: int = 2,
        mtp_weight: float = 0.3,
        mtp_offset: int = 2,
        n_kv_heads: int | None = None,
        d_latent: int | None = None,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_kv_heads is None:
            n_kv_heads = max(1, n_heads // 2)
        self.n_kv_heads = n_kv_heads
        self.d_latent = d_latent
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.context_length = context_length
        self.mtp_weight = mtp_weight
        self.mtp_offset = mtp_offset
        self.moe_blocks = []

        self.embedding = TokenEmbedding(vocab_size, d_model)
        d_head = d_model // n_heads
        blocks = []
        for i in range(n_layers):
            if (i + 1) % decoder_sparse_step == 0:
                block = MoEBlock(
                    d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                    n_experts=n_experts, top_k=top_k, dropout=dropout,
                    rope_base=rope_base, max_len=context_length,
                    n_kv_heads=n_kv_heads, d_latent=d_latent,
                )
                self.moe_blocks.append(block)
            else:
                block = _GQADenseBlock(
                    d_model, n_heads, n_kv_heads, d_head, d_ff, dropout,
                    rope_base, context_length, d_latent,
                )
            blocks.append(block)
        self.blocks = blocks
        self.norm = RMSNorm(d_model)
        self.mtp_head = MTPHead(d_model, vocab_size) if mtp_weight > 0 else None

    def forward(self, input_ids, return_hidden: bool = False):
        xp = get_array_module()
        input_ids = xp.asarray(input_ids)
        h = self.embedding(input_ids)
        positions = xp.arange(input_ids.shape[1])
        for block in self.blocks:
            h = block(h, positions=positions)
        h = self.norm(h)
        logits = h @ self.embedding.W.transpose(1, 0)
        if return_hidden:
            return logits, h
        return logits

    def parameters(self):
        params = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor):
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, Tensor):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
        return params
