from abc import ABC, abstractmethod

import numpy as np

from .autograd import Tensor
from .backend import get_array_module


class Parameter:
    def __init__(self, data: np.ndarray):
        self.data = data
        self.grad = np.zeros_like(data, dtype=float)

    def zero_grad(self):
        self.grad.fill(0)

class Optimizer(ABC):
    def __init__(self, params):
        self.params = list(params)

    @abstractmethod
    def step(self) -> None:
        pass

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad.fill(0)


class Module(ABC):
    def __init__(self):
        self.training = False

    @abstractmethod
    def forward(self, x):
        raise NotImplementedError

    def train(self):
        self.training = True
        for child in self._children():
            child.train()

    def eval(self):
        self.training = False
        for child in self._children():
            child.eval()

    def zero_grad(self):
        for p in self.parameters():
            p.grad.fill(0)

    def parameters(self):
        params = []

        for param in self.__dict__.values():
            if isinstance(param, Tensor):
                params.append(param)

            if isinstance(param, Module):
                params.extend(param.parameters())

            if isinstance(param, (list, tuple)):
                for p in param:
                    if isinstance(p, Tensor):
                        params.append(p)

                    if isinstance(p, Module):
                        params.extend(p.parameters())

        return params

    def _children(self):
        children = []
        for param in self.__dict__.values():
            if isinstance(param, Module):
                children.append(param)
            if isinstance(param, (list, tuple)):
                children.extend(p for p in param if isinstance(p, Module))
        return children

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        np = get_array_module()
        self.input = in_features
        self.output = out_features
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.bias = Tensor(data=np.zeros((1, out_features))) if bias else None
        self.W = Tensor(data=np.random.uniform(-limit, limit, size=(out_features, in_features)))

    def forward(self, x):
        out = x @ self.W.transpose(1, 0)
        if self.bias is not None:
            out = out + self.bias
        return out


class Sigmoid(Module):
    def __init__(self, in_features: int):
        self.input = in_features

    def forward(self, x):
        ones = Tensor(1.0)
        return ones / (ones + (-x).exp())
