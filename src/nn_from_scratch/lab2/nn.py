import numpy as np

from ..core.autograd import Tensor
from ..core.layers import Module


class Conv2d(Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        self._kernel_weights = Tensor(2 * np.random.rand(kernel_size, kernel_size) - 1)

        self.bias = Tensor([2 * np.random.rand() - 1])

    def forward(self, x: Tensor):
        k = self.kernel_size
        s = self.stride
        p = self.padding

        if p:
            x = x.pad(p)

        batch, h, w = x.data.shape

        oh = (h - k) // s + 1
        ow = (w - k) // s + 1

        batch_idx = np.arange(batch)[:, None, None, None, None]

        rows = (
            np.arange(oh)[None, :, None, None, None] * s + np.arange(k)[None, None, None, :, None]
        )

        cols = (
            np.arange(ow)[None, None, :, None, None] * s + np.arange(k)[None, None, None, None, :]
        )

        patches = x[batch_idx, rows, cols]

        patches = patches.reshape(batch * oh * ow, k * k)
        kernel = self._kernel_weights.reshape(k * k, 1)

        out = patches @ kernel

        return out.reshape(batch, oh, ow) + self.bias


class MaxPool2d(Module):
    def __init__(self, kernel_size: int, stride: int | None = None):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size

    def forward(self, x: Tensor):
        k = self.kernel_size
        s = self.stride

        batch, h, w = x.data.shape

        oh = (h - k) // s + 1
        ow = (w - k) // s + 1

        batch_idx = np.arange(batch)[:, None, None, None, None]

        rows = (
            np.arange(oh)[None, :, None, None, None] * s + np.arange(k)[None, None, None, :, None]
        )

        cols = (
            np.arange(ow)[None, None, :, None, None] * s + np.arange(k)[None, None, None, None, :]
        )

        patches = x[batch_idx, rows, cols]

        patches = patches.reshape(batch, oh * ow, k * k)

        out = patches.max(axis=2)

        return out.reshape(batch, oh, ow)
