from collections import deque

import numpy as _cpu_np
import numpy as np

from nn_from_scratch.core.backend import get_array_module

FP16 = np.float16
FP32 = np.float32
FP64 = np.float64


def _compute_dtype(data):
    """Формат внутренних вычислений: fp32-пол для fp16/fp32, у fp64 — родной fp64."""
    return FP64 if data.dtype == FP64 else FP32


def _grad_operand(data):
    """Операнд в backward: fp32 для fp16/fp32-данных, fp64 не трогается."""
    return data if data.dtype == FP64 else data.astype(FP32)


def _binary_out_dtype(a, b):
    """dtype результата бинарной операции: ndim==0-скаляр не повышает формат."""
    if a.ndim == 0:
        return b.dtype
    if b.ndim == 0:
        return a.dtype
    return np.promote_types(a.dtype, b.dtype)


class Tensor:
    def __init__(self, data=None):
        xp = get_array_module()
        self._prev = ()
        self._op = lambda: None
        self.data = xp.asarray(data)
        # dtype передаётся как есть (fp16/fp32/fp64); не-плавающие входы — в fp32
        if self.data.dtype.kind != "f":
            self.data = self.data.astype(FP32)
        self.grad = xp.zeros_like(self.data, dtype=FP32)

    def to(self, dtype):
        """Явное приведение .data; граф сохраняется, градиент проходит насквозь."""
        xp = get_array_module()
        result = Tensor(xp.asarray(self.data, dtype=dtype))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += result.grad

        result._op = _backward
        return result

    def float(self):
        return self.to(FP32)

    def half(self):
        return self.to(FP16)

    def backward(self):
        xp = get_array_module()
        self.grad = xp.ones(self.data.shape, dtype=FP32)
        queue = deque([self])
        dependencies = {}
        visited = set()

        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)

            for p in cur._prev:
                if p not in visited:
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
        xp = get_array_module()
        out_dtype = _binary_out_dtype(self.data, other.data)
        result = Tensor(
            xp.asarray(self.data, dtype=out_dtype) + xp.asarray(other.data, dtype=out_dtype)
        )
        result._prev = (self, other)

        def _backward():
            xp = get_array_module()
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
        xp = get_array_module()
        out_dtype = _binary_out_dtype(self.data, other.data)
        result = Tensor(
            xp.asarray(self.data, dtype=out_dtype) * xp.asarray(other.data, dtype=out_dtype)
        )
        result._prev = (self, other)

        def _backward():
            xp = get_array_module()
            self_grad = result.grad * _grad_operand(other.data)
            while self_grad.ndim > self.data.ndim:
                self_grad = self_grad.sum(axis=0)

            for axis, size in enumerate(self.data.shape):
                if size == 1:
                    self_grad = self_grad.sum(axis=axis, keepdims=True)

            other_grad = result.grad * _grad_operand(self.data)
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
        xp = get_array_module()
        result = Tensor(xp.asarray(self.data, dtype=self.data.dtype) ** power)
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += power * _grad_operand(self.data) ** (power - 1) * result.grad

        result._op = _backward
        return result

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return self * (other**-1)
        return self * (Tensor(other) ** -1)

    def exp(self):
        xp = get_array_module()
        # exp считается в fp32 (для fp16-входа результат остаётся fp32,
        # как в torch.autocast: иначе fp16 переполнился бы на e^20)
        src = xp.asarray(self.data, dtype=_compute_dtype(self.data))
        result = Tensor(xp.exp(src))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += _grad_operand(result.data) * result.grad

        result._op = _backward
        return result

    def log(self):
        xp = get_array_module()
        src = xp.asarray(self.data, dtype=_compute_dtype(self.data))
        result = Tensor(xp.log(src))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += result.grad / _grad_operand(self.data)

        result._op = _backward
        return result

    def sum(self, axis=None, keepdims=False):
        xp = get_array_module()
        # редукция считается в fp32/fp64, наружу отдаётся dtype источника
        src = xp.asarray(self.data, dtype=_compute_dtype(self.data))
        result = Tensor(xp.sum(src, axis=axis, keepdims=keepdims).astype(self.data.dtype))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            grad = result.grad
            if axis is not None and not keepdims:
                grad = xp.expand_dims(grad, axis=axis)
            self.grad += xp.broadcast_to(grad, self.data.shape)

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
        xp = get_array_module()
        src = xp.asarray(self.data, dtype=_compute_dtype(self.data))
        result = Tensor(xp.tanh(src).astype(self.data.dtype))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += (1 - _grad_operand(result.data) ** 2) * result.grad

        result._op = _backward
        return result

    def masked_fill(self, mask, value):
        xp = get_array_module()
        mask = xp.asarray(mask, dtype=bool)
        data = xp.where(mask, value, self.data)
        result = Tensor(data.astype(self.data.dtype))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += xp.where(mask, 0.0, result.grad)

        result._op = _backward
        return result

    def __matmul__(self, other):
        xp = get_array_module()
        out_dtype = np.promote_types(self.data.dtype, other.data.dtype)

        if out_dtype == FP64:
            data = self.data @ other.data
        else:
            # матричное произведение аккумулируется в fp32
            a = xp.asarray(self.data, dtype=FP32)
            b = xp.asarray(other.data, dtype=FP32)
            data = (a @ b).astype(out_dtype)

        result = Tensor(data)
        result._prev = (
            self,
            other,
        )

        def _backward():
            xp = get_array_module()
            self_grad = result.grad @ _grad_operand(xp.swapaxes(other.data, -1, -2))
            other_grad = _grad_operand(xp.swapaxes(self.data, -1, -2)) @ result.grad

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
        xp = get_array_module()
        old_shape = self.data.shape
        result = Tensor(xp.reshape(self.data, shape))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            self.grad += xp.reshape(result.grad, old_shape)

        result._op = _backward
        return result

    def transpose(self, *axes):
        xp = get_array_module()
        result = Tensor(xp.transpose(self.data, axes))
        result._prev = (self,)
        inverse_axes = _cpu_np.argsort(axes)

        def _backward():
            xp = get_array_module()
            self.grad += xp.transpose(result.grad, inverse_axes)

        result._op = _backward
        return result

    def pad(self, padding):
        xp = get_array_module()
        p = padding

        result = Tensor(xp.pad(self.data, ((p, p), (p, p))))

        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            if p == 0:
                self.grad += result.grad
            else:
                self.grad += result.grad[p:-p, p:-p]

        result._op = _backward
        return result

    def max(self, axis=None, keepdims=False):
        xp = get_array_module()
        result = Tensor(xp.max(self.data, axis=axis, keepdims=keepdims))
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            grad = result.grad
            max_values = result.data

            if axis is not None and not keepdims:
                grad = xp.expand_dims(grad, axis=axis)
                max_values = xp.expand_dims(max_values, axis=axis)

            mask = self.data == max_values
            count = mask.sum(axis=axis, keepdims=True)

            self.grad += mask * xp.broadcast_to(grad, self.data.shape) / count

        result._op = _backward
        return result

    def __getitem__(self, idx):
        result = Tensor(self.data[idx])
        result._prev = (self,)

        def _backward():
            xp = get_array_module()
            xp.add.at(self.grad, idx, result.grad)

        result._op = _backward
        return result

    def scatter_add(self, idx, value):
        xp = get_array_module()
        data = xp.array(self.data, copy=True)
        xp.add.at(data, idx, xp.asarray(value.data))
        result = Tensor(data)
        result._prev = (self, value)

        def _backward():
            self.grad += result.grad
            value.grad += result.grad[idx]

        result._op = _backward
        return result

    @staticmethod
    def concatenate(tensors, axis=0):
        xp = get_array_module()
        tensors = tuple(tensors)
        out_dtype = np.result_type(*(t.data.dtype for t in tensors))
        result = Tensor(
            xp.concatenate([xp.asarray(t.data, dtype=out_dtype) for t in tensors], axis=axis)
        )
        result._prev = tensors

        def _backward():
            xp = get_array_module()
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
    def __init__(self, label_smoothing: float = 0.0):
        self.label_smoothing = float(label_smoothing)
        self.result = None

    def forward(self, logits: Tensor, target: np.ndarray) -> Tensor:
        xp = get_array_module()
        if logits.data.ndim == 1:
            logits = logits.reshape(1, logits.data.shape[0])
            target = xp.asarray([target], dtype=int)
        else:
            target = xp.asarray(target, dtype=int)

        # softmax-часть всегда в fp32 (у fp16-логитов exp переполнился бы)
        logits = logits.to(_compute_dtype(logits.data))
        rows = xp.arange(logits.data.shape[0])

        max_logits = logits.max(axis=1, keepdims=True)

        shifted = logits - max_logits
        log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
        nll = -log_probs[(rows, target)]

        if self.label_smoothing > 0.0:
            smooth = -log_probs.mean(axis=1)
            per_sample = (
                Tensor(1.0 - self.label_smoothing) * nll + Tensor(self.label_smoothing) * smooth
            )
        else:
            per_sample = nll

        self.result = per_sample.mean()
        return self.result

    def backward(self):
        self.result.backward()

    def __call__(self, logits, target):
        return self.forward(logits, target)
