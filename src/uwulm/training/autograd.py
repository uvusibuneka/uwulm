import math
import numpy as np
from collections import deque

class Tensor:
    def __init__(self, data = None):
        self._prev = ()
        self._op = lambda: None
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)

    def backward(self):
        self.grad = np.ones_like(self.data)
        queue = deque([self])
        dependencies = {}
        visited = set()
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for p in cur._prev:
                if not p in visited:
                    queue.append(p)
                dependencies[p] = dependencies.get(p, 0) + 1

        queue = deque([self])
        while queue:
            cur = queue.popleft()
            cur._op()
            for p in cur._prev:
                dependencies[p] -= 1
                if dependencies[p] == 0:
                    queue.append(p)

    def __add__(self, other: "Tensor"):
        result = Tensor(self.data + other.data)
        result._prev = (self, other)
        def _backward():
            self_grad = result.grad
            while self_grad.ndim > self.data.ndim:
                self_grad = self_grad.sum(axis=0)
            for axis, size in enumerate(self.data.shape):
                if size == 1:
                    self_grad = self_grad.sum(axis=axis, keepdims=True)

            other_grad = result.grad
            while other_grad.ndim > other.data.ndim:
                other_grad = other_grad.sum(axis=0)
            for axis, size in enumerate(other.data.shape):
                if size == 1:
                    other_grad = other_grad.sum(axis=axis, keepdims=True)

            self.grad += self_grad
            other.grad += other_grad
        result._op = _backward
        return result

    def __mul__(self, other: "Tensor"):
        result = Tensor(self.data * other.data)
        result._prev = (self, other)
        def _backward():
            self_grad = result.grad * other.data
            while self_grad.ndim > self.data.ndim:
                self_grad = self_grad.sum(axis=0)
            for axis, size in enumerate(self.data.shape):
                if size == 1:
                    self_grad = self_grad.sum(axis=axis, keepdims=True)

            other_grad = result.grad * self.data
            while other_grad.ndim > other.data.ndim:
                other_grad = other_grad.sum(axis=0)
            for axis, size in enumerate(other.data.shape):
                if size == 1:
                    other_grad = other_grad.sum(axis=axis, keepdims=True)

            self.grad += self_grad
            other.grad += other_grad
        result._op = _backward
        return result

    def __neg__(self):
        return self * Tensor(-1.0)

    def __sub__(self, other):
        return self + (-other)
        
    def __pow__(self, power):
        result = Tensor(self.data ** power)
        result._prev = (self,)
        def _backward():
            self.grad += (
                power * 
                (self.data) ** (power - 1) *
                result.grad
            )
        result._op = _backward
        return result

    def __truediv__(self, other):
        return self * (other ** -1)

    def exp(self):
        result = Tensor(np.exp(self.data))
        result._prev = (self,)
        def _backward():
            self.grad += result.data * result.grad
        result._op = _backward
        return result
    
    def log(self):
        result = Tensor(np.log(self.data))
        result._prev = (self,)
        def _backward():
            self.grad += result.grad/self.data 
        result._op = _backward
        return result

    def sum(self, axis=None, keepdims=False):
        result = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims))
        result._prev = (self,)
        def _backward():
            grad = result.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += np.broadcast_to(
                grad,
                self.data.shape
            )
        result._op = _backward        
        return result

    def mean(self):
        return self.sum() / Tensor(self.data.size)

    def __matmul__(self, other):
        result = Tensor(self.data @ other.data)
        result._prev = (self, other,)
        def _backward():
            self_grad = result.grad @ np.swapaxes(other.data, -1, -2)
            other_grad = np.swapaxes(self.data, -1, -2) @ result.grad

            while self_grad.ndim > self.data.ndim:
                self_grad = self_grad.sum(axis=0)
            for axis, size in enumerate(self.data.shape[:-2]):
                if size == 1:
                    self_grad = self_grad.sum(axis=axis, keepdims=True)

            while other_grad.ndim > other.data.ndim:
                other_grad = other_grad.sum(axis=0)
            for axis, size in enumerate(other.data.shape[:-2]):
                if size == 1:
                    other_grad = other_grad.sum(axis=axis, keepdims=True)

            self.grad += self_grad
            other.grad += other_grad
        result._op = _backward
        return result

    def reshape(self, *shape):
        old_shape = self.data.shape
        result = Tensor(np.reshape(self.data, shape))
        result._prev = (self,)
        def _backward():
            self.grad += np.reshape(result.grad, old_shape)
        result._op = _backward
        return result

    def transpose(self, *axes):
        result = Tensor(np.transpose(self.data, axes))
        result._prev = (self,)
        inverse_axes = np.argsort(axes)
        def _backward():
            self.grad += np.transpose(result.grad, inverse_axes)
        result._op = _backward
        return result

    def max(self, axis=None, keepdims=False):
        result = Tensor(
            np.max(
                self.data,
                axis=axis,
                keepdims=keepdims
            )
        )
        result._prev = (self,)

        def _backward():
            grad = result.grad
            max_values = result.data

            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
                max_values = np.expand_dims(max_values, axis=axis)

            mask = self.data == max_values
            count = mask.sum(axis=axis, keepdims=True)

            self.grad += (
                mask
                * np.broadcast_to(grad, self.data.shape)
                / count
            )

        result._op = _backward
        return result

    def __getitem__(self, idx):
        result = Tensor(self.data[idx])
        result._prev = (self,)
        def _backward():
            np.add.at(self.grad, idx, result.grad)
        result._op = _backward
        return result


class CrossEntropyLoss:
    def __init__(self):
        self.result = None

    def forward(
        self,
        logits: Tensor,
        target: np.ndarray
    ) -> Tensor:
        rows = np.arange(logits.data.shape[0])

        max_logits = logits.max(
            axis=1,
            keepdims=True
        )

        shifted = logits - max_logits

        correct_logits = shifted[
            (rows, target)
        ]

        log_sum_exp = (
            shifted
            .exp()
            .sum(axis=1)
            .log()
        )

        self.result = (-correct_logits + log_sum_exp).mean()
        return self.result

    def backward(self):
        self.result.backward()