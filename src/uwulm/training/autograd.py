import math
import numpy as np
import numpy as _cpu_np
from collections import deque

from uwulm.training.backend import get_array_module, to_numpy

class Tensor:
    def __init__(self, data = None):
        np = get_array_module()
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

    # result = self + other

    # dL/dself  = dL/dresult * dresult/dself  = dL/dresult * 1 = dL/dresult
    # dL/dother = dL/dresult * dresult/dother = dL/dresult * 1 = dL/dresult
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

    
    # result = self * other

    # dL/dself  = dL/dresult * dresult/dself  = dL/dresult * other
    # dL/dother = dL/dresult * dresult/dother = dL/dresult * self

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
        np = get_array_module()
        result = Tensor(np.exp(self.data))
        result._prev = (self,)
        def _backward():
            self.grad += result.data * result.grad
        result._op = _backward
        return result
    
    def log(self):
        np = get_array_module()
        result = Tensor(np.log(self.data))
        result._prev = (self,)
        def _backward():
            self.grad += result.grad/self.data 
        result._op = _backward
        return result

    def sum(self, axis=None, keepdims=False):
        np = get_array_module()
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

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            denom = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            denom = 1
            for ax in axes:
                denom *= self.data.shape[ax]
        return self.sum(axis=axis, keepdims=keepdims) / Tensor(denom)

    def tanh(self):
        np = get_array_module()
        result = Tensor(np.tanh(self.data))
        result._prev = (self,)
        def _backward():
            self.grad += (1 - result.data ** 2) * result.grad
        result._op = _backward
        return result

    def masked_fill(self, mask, value):
        np = get_array_module()
        mask = np.asarray(mask, dtype=bool)
        data = np.where(mask, value, self.data)
        result = Tensor(data)
        result._prev = (self,)
        def _backward():
            self.grad += np.where(mask, 0.0, result.grad)
        result._op = _backward
        return result

    def __matmul__(self, other):
        np = get_array_module()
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
        np = get_array_module()
        old_shape = self.data.shape
        result = Tensor(np.reshape(self.data, shape))
        result._prev = (self,)
        def _backward():
            self.grad += np.reshape(result.grad, old_shape)
        result._op = _backward
        return result

    def transpose(self, *axes):
        np = get_array_module()
        result = Tensor(np.transpose(self.data, axes))
        result._prev = (self,)
        inverse_axes = _cpu_np.argsort(axes)
        def _backward():
            self.grad += np.transpose(result.grad, inverse_axes)
        result._op = _backward
        return result

    def pad(self, padding):
        np = get_array_module()
        p = padding

        result = Tensor(
            np.pad(
                self.data,
                ((p, p), (p, p))
            )
        )

        result._prev = (self,)

        def _backward():
            if p == 0:
                self.grad += result.grad
            else:
                self.grad += result.grad[p:-p, p:-p]

        result._op = _backward
        return result

    def max(self, axis=None, keepdims=False):
        np = get_array_module()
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
            np = get_array_module()
            np.add.at(self.grad, idx, result.grad)
        result._op = _backward
        return result

    @staticmethod
    def concatenate(tensors, axis=0):
        np = get_array_module()
        tensors = tuple(tensors)
        result = Tensor(np.concatenate([tensor.data for tensor in tensors], axis=axis))
        result._prev = tensors

        def _backward():
            start = 0
            for tensor in tensors:
                width = tensor.data.shape[axis]
                slices = [slice(None)] * result.grad.ndim
                slices[axis] = slice(start, start + width)
                tensor.grad += result.grad[tuple(slices)]
                start += width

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
        np = get_array_module()
        if logits.data.ndim == 1:
            logits = logits.reshape(1, logits.data.shape[0])
            target = np.asarray([target], dtype=int)
        else:
            target = np.asarray(target, dtype=int)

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

    def __call__(self, logits, target):
        return self.forward(logits, target)
