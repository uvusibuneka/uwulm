from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from .autograd import Tensor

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
            p.zero_grad()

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
