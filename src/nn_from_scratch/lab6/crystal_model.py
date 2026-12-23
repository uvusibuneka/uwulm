from __future__ import annotations

import numpy as np

from ..core.autograd import Tensor
from ..core.backend import get_array_module

class _BackendProxy:


    def __getattr__(self, name):
        return getattr(get_array_module(), name)


xp = _BackendProxy()


def _scatter_add(out, index, value):
    get_array_module().add.at(out, index, value)


def _scatter_add_rows(out, index, values):


    get_array_module().add.at(out, index, values)


def _glorot(rng, shape):
    limit = np.sqrt(6.0 / (shape[0] + shape[1]))
    return rng.uniform(-limit, limit, size=shape)


def _sigmoid(x):
    output = xp.empty_like(x)
    positive = x >= 0
    output[positive] = 1.0 / (1.0 + xp.exp(-x[positive]))
    exponent = xp.exp(x[~positive])
    output[~positive] = exponent / (1.0 + exponent)
    return output


def _layernorm_forward(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    inverse_std = 1.0 / xp.sqrt(variance + eps)
    normalized = centered * inverse_std
    output = normalized * gamma + beta
    return output, (normalized, inverse_std)


def _layernorm_backward(gradient, cache, gamma):
    normalized, inverse_std = cache
    d_normalized = gradient * gamma
    d_centered = inverse_std * (
        d_normalized
        - d_normalized.mean(axis=-1, keepdims=True)
        - normalized * (d_normalized * normalized).mean(axis=-1, keepdims=True)
    )
    axes = tuple(range(gradient.ndim - 1))
    d_gamma = (gradient * normalized).sum(axis=axes)
    d_beta = gradient.sum(axis=axes)
    return d_centered, d_gamma, d_beta


class _Dropout:
    def __init__(self, probability, rng):
        self.probability = float(probability)
        self.rng = rng

    def forward(self, x, training):
        if not training or self.probability <= 0.0:
            return x, None
        mask = xp.asarray(self.rng.random(x.shape))
        mask = (mask >= self.probability) / (1.0 - self.probability)
        return x * mask, mask

    def backward(self, gradient, mask):
        return gradient if mask is None else gradient * mask


class CrystalGNN:


    def __init__(
        self,
        vocab_size: int = 5,
        d_model: int = 48,
        n_layers: int = 3,
        head_hidden: int = 128,
        dropout: float = 0.10,
        edge_dim: int = 33,
        global_dim: int = 10,
        pooling: str = "meanmax",
        jk: str = "concat",
        n_targets: int = 1,
        seed: int = 42,
        attention: str = "none",
    ):
        if pooling not in {"mean", "meanmax", "meanmaxsum"}:
            raise ValueError(f"unknown pooling: {pooling}")
        if jk not in {"none", "concat"}:
            raise ValueError(f"unknown jk: {jk}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.edge_dim = edge_dim
        self.global_dim = global_dim
        if attention not in {"none", "uniform", "dot", "edge"}:
            raise ValueError(f"unknown attention: {attention}")
        self.attention = attention
        self.pooling = pooling
        self.jk = jk
        self.n_targets = n_targets
        self.training = False
        self.rng = np.random.default_rng(seed)
        self.dropout = _Dropout(dropout, self.rng)
        self.params: list[Tensor] = []

        self.embedding = self._new((vocab_size, d_model), scale=0.10)
        self.embedding.data[0] = 0.0
        self.degree_weight = self._new((1, d_model))
        self.degree_bias = self._new((d_model,))
        self.embed_gamma = self._new((d_model,), constant=1.0)
        self.embed_beta = self._new((d_model,), constant=0.0)
        self.edge_weight = self._new((d_model, edge_dim))
        self.edge_bias = self._new((d_model,))

        self.blocks = []
        for _ in range(n_layers):
            self.blocks.append(
                {
                    "w_gate": self._new((d_model, d_model)),
                    "b_gate": self._new((d_model,)),
                    "w_self": self._new((d_model, d_model)),
                    "b_self": self._new((d_model,)),
                    "w_msg": self._new((d_model, d_model)),
                    "b_msg": self._new((d_model,)),
                    "gamma": self._new((d_model,), constant=1.0),
                    "beta": self._new((d_model,), constant=0.0),
                }
            )

        self.final_gamma = self._new((d_model,), constant=1.0)
        self.final_beta = self._new((d_model,), constant=0.0)

        pooled_per_state = 2 if pooling in {"meanmax", "meanmaxsum"} else 1
        if pooling == "meanmaxsum":
            pooled_per_state += 1
        n_states = n_layers + 1 if jk == "concat" else 1
        pooled_dim = n_states * pooled_per_state * d_model + global_dim
        half = max(head_hidden // 2, 16)

        self.w_head_1 = self._new((head_hidden, pooled_dim))
        self.b_head_1 = self._new((head_hidden,))
        self.w_head_2 = self._new((half, head_hidden))
        self.b_head_2 = self._new((half,))
        self.w_head_3 = self._new((n_targets, half))
        self.b_head_3 = self._new((n_targets,))

    def _new(self, shape, scale=None, constant=None):
        if constant is not None:
            data = xp.full(shape, constant, dtype=float)
        elif scale is not None:
            data = self.rng.normal(0.0, scale, size=shape)
        elif len(shape) == 1:
            data = xp.zeros(shape, dtype=float)
        else:
            data = _glorot(self.rng, shape)
        parameter = Tensor(data)
        parameter.data = parameter.data.astype(xp.float32)
        parameter.grad = xp.zeros_like(parameter.data)
        self.params.append(parameter)
        return parameter

    def parameters(self):
        return self.params

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def zero_grad(self):
        for parameter in self.params:
            parameter.grad.fill(0.0)

    def __call__(self, batch):
        return self.forward(batch)

    def forward(self, batch):
        z = xp.asarray(batch["z"], dtype=xp.int64)
        degree = xp.asarray(batch["degree"], dtype=xp.float32)
        mask = xp.asarray(batch["mask"], dtype=xp.float32).reshape(-1, 1)
        src = xp.asarray(batch["src"], dtype=xp.int64)
        dst = xp.asarray(batch["dst"], dtype=xp.int64)
        edge_input = xp.asarray(batch["edge"], dtype=xp.float32)
        global_features = xp.asarray(batch["global"], dtype=xp.float32)
        batch_size, n_max = z.shape
        n_nodes = batch_size * n_max
        batch_index = xp.repeat(xp.arange(batch_size), n_max)

        h = (
            self.embedding.data[z.reshape(-1)]
            + degree.reshape(-1, 1) @ self.degree_weight.data
            + self.degree_bias.data
        )
        h, embed_norm_cache = _layernorm_forward(
            h, self.embed_gamma.data, self.embed_beta.data
        )
        h = h * mask
        edge = edge_input @ self.edge_weight.data.T + self.edge_bias.data

        dropout_mask = None
        if self.training and self.dropout.probability > 0:
            h, dropout_mask = self.dropout.forward(h, True)
            h = h * mask

        states = [h]
        block_caches = []
        for block in self.blocks:
            gate_pre = edge @ block["w_gate"].data.T + block["b_gate"].data
            gate = _sigmoid(gate_pre)
            message = h[src] * gate
            aggregated = xp.zeros((n_nodes, self.d_model), dtype=xp.float32)
            attention = None
            if self.attention != "none":
                if self.attention == "dot":
                    scores = (h[src] * h[dst]).sum(axis=1) / self.d_model**0.5
                elif self.attention == "edge":
                    scores = gate_pre.mean(axis=1)
                else:
                    scores = xp.zeros(len(dst), dtype=h.dtype)
                maxima = xp.full(n_nodes, -xp.inf, dtype=scores.dtype)
                xp.maximum.at(maxima, dst, scores)
                weights = xp.exp(scores - maxima[dst])
                denominator = xp.zeros(n_nodes, dtype=weights.dtype)
                xp.add.at(denominator, dst, weights)
                attention = weights / denominator[dst]
            _scatter_add(
                aggregated, dst, message if attention is None else message * attention[:, None]
            )
            h_self = h @ block["w_self"].data.T + block["b_self"].data
            pre_activation = h_self + aggregated @ block["w_msg"].data.T + block["b_msg"].data
            activation_gate = _sigmoid(pre_activation)
            activated = pre_activation * activation_gate
            h_new, norm_cache = _layernorm_forward(
                activated, block["gamma"].data, block["beta"].data
            )
            h_new = h_new * mask
            block_caches.append(
                {
                    "h_in": h,
                    "src": src,
                    "dst": dst,
                    "gate": gate,
                    "message": message,
                    "attention": attention,
                    "aggregated": aggregated,
                    "h_self": h_self,
                    "pre_activation": pre_activation,
                    "activation_gate": activation_gate,
                    "norm_cache": norm_cache,
                }
            )
            h = h_new
            states.append(h)

        final_state, final_norm_cache = _layernorm_forward(
            states[-1], self.final_gamma.data, self.final_beta.data
        )
        states[-1] = final_state

        node_counts = xp.bincount(batch_index, weights=mask[:, 0], minlength=batch_size)
        node_counts = xp.maximum(node_counts, 1.0)
        mask_bool = mask[:, 0] > 0.5
        pooled_parts = []
        pool_caches = []
        states_for_pool = states if self.jk == "concat" else [states[-1]]
        for state in states_for_pool:
            mean = xp.zeros((batch_size, self.d_model), dtype=xp.float32)
            _scatter_add(mean, batch_index, state * mask)
            mean /= node_counts[:, None]
            pieces = [mean]
            argmax_flat = None
            if self.pooling in {"meanmax", "meanmaxsum"}:
                maximum = xp.zeros((batch_size, self.d_model), dtype=xp.float32)
                argmax_flat = xp.zeros((batch_size, self.d_model), dtype=xp.int64)
                for graph in range(batch_size):
                    start = graph * n_max
                    stop = start + n_max
                    values = xp.where(mask_bool[start:stop, None], state[start:stop], -xp.inf)
                    local = xp.argmax(values, axis=0)
                    argmax_flat[graph] = start + local
                    maximum[graph] = state[argmax_flat[graph], xp.arange(self.d_model)]
                pieces.append(maximum)
            if self.pooling == "meanmaxsum":
                summary = xp.zeros((batch_size, self.d_model), dtype=xp.float32)
                _scatter_add(summary, batch_index, state * mask)
                summary /= 192.0
                pieces.append(summary)
            pooled_parts.append(xp.concatenate(pieces, axis=1))
            pool_caches.append({"argmax": argmax_flat})

        features = xp.concatenate(pooled_parts, axis=1)
        if self.global_dim:
            features = xp.concatenate([features, global_features], axis=1)
        features, head_dropout_mask = self.dropout.forward(features, self.training)
        head_1 = features @ self.w_head_1.data.T + self.b_head_1.data
        gate_1 = _sigmoid(head_1)
        activated_1 = head_1 * gate_1
        head_2 = activated_1 @ self.w_head_2.data.T + self.b_head_2.data
        gate_2 = _sigmoid(head_2)
        activated_2 = head_2 * gate_2
        prediction = activated_2 @ self.w_head_3.data.T + self.b_head_3.data

        cache = {
            "z": z,
            "degree": degree,
            "mask": mask,
            "src": src,
            "dst": dst,
            "edge_input": edge_input,
            "edge": edge,
            "batch_index": batch_index,
            "batch_size": batch_size,
            "n_max": n_max,
            "n_nodes": n_nodes,
            "node_counts": node_counts,
            "embed_norm_cache": embed_norm_cache,
            "dropout_mask": dropout_mask,
            "block_caches": block_caches,
            "states": states,
            "final_norm_cache": final_norm_cache,
            "pool_caches": pool_caches,
            "features": features,
            "head_dropout_mask": head_dropout_mask,
            "activated_1": activated_1,
            "activated_2": activated_2,
            "gate_1": gate_1,
            "gate_2": gate_2,
            "head_1": head_1,
            "head_2": head_2,
        }
        self._cache = cache
        return prediction, cache

    def backward(self, gradient):
        cache = self._cache
        d_model = self.d_model
        batch_size = cache["batch_size"]
        mask = cache["mask"]
        src = cache["src"]
        dst = cache["dst"]
        batch_index = cache["batch_index"]
        node_counts = cache["node_counts"]


        d_head_3 = xp.asarray(gradient, dtype=float).reshape(batch_size, self.n_targets)
        self.w_head_3.grad += d_head_3.T @ cache["activated_2"]
        self.b_head_3.grad += d_head_3.sum(axis=0)
        d_activated_2 = d_head_3 @ self.w_head_3.data
        gate_2 = cache["gate_2"]
        d_head_2 = d_activated_2 * (gate_2 + cache["head_2"] * gate_2 * (1.0 - gate_2))
        self.w_head_2.grad += d_head_2.T @ cache["activated_1"]
        self.b_head_2.grad += d_head_2.sum(axis=0)
        d_activated_1 = d_head_2 @ self.w_head_2.data
        gate_1 = cache["gate_1"]
        d_head_1 = d_activated_1 * (gate_1 + cache["head_1"] * gate_1 * (1.0 - gate_1))
        self.w_head_1.grad += d_head_1.T @ cache["features"]
        self.b_head_1.grad += d_head_1.sum(axis=0)
        d_features = d_head_1 @ self.w_head_1.data
        d_features = self.dropout.backward(d_features, cache["head_dropout_mask"])
        d_pooled = d_features[:, : d_features.shape[1] - self.global_dim]


        all_states = cache["states"]
        d_states = [xp.zeros_like(state) for state in all_states]
        pooled_indices = (
            list(range(len(all_states))) if self.jk == "concat" else [len(all_states) - 1]
        )
        width = d_pooled.shape[1] // len(pooled_indices)
        for position, state_index in enumerate(pooled_indices):
            piece = d_pooled[:, position * width:(position + 1) * width]
            offset = 0
            d_mean = piece[:, offset:offset + d_model]
            offset += d_model
            mean_gradient = (d_mean / node_counts[:, None])[batch_index]
            d_states[state_index] += mean_gradient
            if self.pooling in {"meanmax", "meanmaxsum"}:
                d_max = piece[:, offset:offset + d_model]
                offset += d_model
                argmax = cache["pool_caches"][position]["argmax"]
                for graph in range(batch_size):
                    _scatter_add(d_states[state_index], (argmax[graph], xp.arange(d_model)), d_max[graph])
            if self.pooling == "meanmaxsum":
                d_sum = piece[:, offset:offset + d_model]
                d_states[state_index] += (d_sum / 192.0)[batch_index]


        d_last, d_gamma_final, d_beta_final = _layernorm_backward(
            d_states[-1], cache["final_norm_cache"], self.final_gamma.data
        )
        self.final_gamma.grad += d_gamma_final
        self.final_beta.grad += d_beta_final
        d_states[-1] = d_last

        d_h_next = d_states[-1]
        d_edge = xp.zeros((len(src), d_model), dtype=xp.float32)

        for layer in range(len(self.blocks) - 1, -1, -1):
            block = self.blocks[layer]
            block_cache = cache["block_caches"][layer]
            d_h_out = d_h_next * mask
            d_activated, d_gamma, d_beta = _layernorm_backward(
                d_h_out, block_cache["norm_cache"], block["gamma"].data
            )
            block["gamma"].grad += d_gamma
            block["beta"].grad += d_beta
            activation_gate = block_cache["activation_gate"]
            d_pre = d_activated * (
                activation_gate
                + block_cache["pre_activation"] * activation_gate * (1.0 - activation_gate)
            )

            block["w_msg"].grad += d_pre.T @ block_cache["aggregated"]
            block["b_msg"].grad += d_pre.sum(axis=0)
            d_aggregated = d_pre @ block["w_msg"].data

            block["w_self"].grad += d_pre.T @ block_cache["h_in"]
            block["b_self"].grad += d_pre.sum(axis=0)
            d_h_in = d_pre @ block["w_self"].data

            d_message = d_aggregated[dst]
            attention = block_cache["attention"]
            if attention is not None:
                centered_message = block_cache["message"] - block_cache["aggregated"][dst]
                d_score = attention * (d_message * centered_message).sum(axis=1)
                d_message = d_message * attention[:, None]
                if self.attention == "dot":
                    h_in = block_cache["h_in"]
                    scale = d_score[:, None] / d_model**0.5
                    _scatter_add(d_h_in, src, scale * h_in[dst])
                    _scatter_add(d_h_in, dst, scale * h_in[src])
            _scatter_add(d_h_in, src, d_message * block_cache["gate"])

            gate = block_cache["gate"]
            d_gate_pre = d_message * block_cache["h_in"][src] * gate * (1.0 - gate)
            if self.attention == "edge":
                d_gate_pre += d_score[:, None] / d_model
            block["w_gate"].grad += d_gate_pre.T @ cache["edge"]
            block["b_gate"].grad += d_gate_pre.sum(axis=0)
            d_edge += d_gate_pre @ block["w_gate"].data

            d_h_next = d_states[layer] + d_h_in


        d_h_0 = d_h_next
        if cache["dropout_mask"] is not None:
            d_h_0 = self.dropout.backward(d_h_0, cache["dropout_mask"])
        d_h_0 = d_h_0 * mask
        d_embed_sum, d_gamma_embed, d_beta_embed = _layernorm_backward(
            d_h_0, cache["embed_norm_cache"], self.embed_gamma.data
        )
        self.embed_gamma.grad += d_gamma_embed
        self.embed_beta.grad += d_beta_embed
        _scatter_add_rows(self.embedding.grad, cache["z"].reshape(-1), d_embed_sum)
        degree_flat = cache["degree"].reshape(-1, 1)
        self.degree_weight.grad += degree_flat.T @ d_embed_sum
        self.degree_bias.grad += d_embed_sum.sum(axis=0)

        self.edge_weight.grad += d_edge.T @ cache["edge_input"]
        self.edge_bias.grad += d_edge.sum(axis=0)

