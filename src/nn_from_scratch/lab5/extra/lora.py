"""LoRA на самописном графе: замороженный Linear + обучаемые A/B.

Классика Hu et al., 2021: W (out×in) заморожен, рядом низкоранговые
A (r×in), B (out×r); forward: x@W^T + (alpha/r) * (x@A^T)@B^T.
B инициализируется нулями — на старте адаптер ничего не меняет.

Библиотеки не используются — только наш Tensor/Module.
"""

import json

import numpy as np

from ...core.autograd import Tensor
from ...core.backend import get_array_module, to_numpy
from ...core.layers import Linear, Module


class LoRALinear(Module):
    def __init__(self, base: Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")

        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = float(alpha) / float(rank)

        in_features, out_features = base.input, base.output
        # A ~ N(0, 1/in), B = 0: delta = 0 на первом шаге
        self.A = Tensor(
            np.random.randn(rank, in_features) / np.sqrt(in_features)
        )
        self.B = Tensor(np.zeros((out_features, rank)))

    def forward(self, x):
        base_out = self.base(x)  # замороженный путь
        lora = (x @ self.A.transpose(1, 0)) @ self.B.transpose(1, 0)
        return base_out + lora * Tensor(self.scale)

    def trainable_parameters(self):
        return [self.A, self.B]

    def merge(self):
        """Откат к чистому Linear (сохранить веса адаптера нужно заранее)."""
        return self.base

    def state(self):
        return {
            "A": to_numpy(self.A.data).copy(),
            "B": to_numpy(self.B.data).copy(),
            "rank": self.rank,
            "alpha": self.alpha,
        }


def attach_lora(
    model: Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_attrs: tuple[str, ...] = ("Wq", "Wk", "Wv", "Wo", "fc1", "fc2"),
):
    """Замена Linear на LoRALinear по путям вида blocks.<i>.attn_layer.Wq.

    Возвращает словарь {путь: LoRALinear} — по нему сохраняется/восстанавл
    ивается состояние адаптеров.
    """
    attached = {}

    def walk(node: Module, path: str):
        for attr_name in list(node.__dict__.keys()):
            child = node.__dict__[attr_name]
            child_path = f"{path}.{attr_name}" if path else attr_name
            if isinstance(child, Linear) and attr_name in target_attrs:
                lora = LoRALinear(child, rank=rank, alpha=alpha)
                node.__dict__[attr_name] = lora
                attached[child_path] = lora
            elif isinstance(child, Module):
                walk(child, child_path)
            elif isinstance(child, (list, tuple)):
                for i, item in enumerate(child):
                    if isinstance(item, Module):
                        walk(item, f"{child_path}[{i}]")

    walk(model, "")
    return attached


def lora_parameters(attached: dict) -> list[Tensor]:
    params = []
    for lora in attached.values():
        params.extend(lora.trainable_parameters())
    return params


def frozen_parameters(model: Module, attached: dict) -> list[Tensor]:
    """Все параметры, кроме адаптерных (для zero_grad между шагами)."""
    adapter_ids = {id(p) for p in lora_parameters(attached)}
    trainable = []
    for p in model.parameters():
        if id(p) not in adapter_ids:
            trainable.append(p)
    return trainable


def save_lora(attached: dict, path):
    """Сохраняет адаптеры (cupy-массивы конвертируются в numpy)."""
    arrays = {}
    for index, (_, lora) in enumerate(sorted(attached.items())):
        state = lora.state()
        arrays[f"{index:d}_A"] = to_numpy(state["A"])
        arrays[f"{index:d}_B"] = to_numpy(state["B"])
    np.savez(path, **arrays)


def save_lora_paths(attached: dict, path):
    """JSON со списком путей адаптеров (порядок соответствует save_lora)."""
    paths = [key for key, _ in sorted(attached.items())]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(paths, f, ensure_ascii=False, indent=2)


def load_lora_into_model(model: Module, path) -> dict:
    """Восстанавливает адаптеры, сохранённые save_lora (нужна та же топология)."""
    xp = get_array_module()
    attached = attach_lora(model)
    with np.load(path) as blob:
        state = {key: blob[key] for key in blob.files}
        for index, (_, lora) in enumerate(sorted(attached.items())):
            key_a = f"{index:d}_A"
            if key_a not in state:
                raise KeyError(f"missing {key_a} in {path}")
            lora.A.data[...] = xp.asarray(state[key_a])
            lora.B.data[...] = xp.asarray(state[f"{index:d}_B"])
    return attached
