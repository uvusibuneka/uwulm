import numpy as np

from ..core.datasets import Dataset


class SequenceDataset(Dataset):

    def __init__(self, x: np.ndarray, y: np.ndarray | None = None):
        if y is not None and len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, key):
        if self.y is None:
            return self.x[key]
        return self.x[key], self.y[key]
