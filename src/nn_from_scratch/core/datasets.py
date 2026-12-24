from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Dataset(ABC):
    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, key):
        raise NotImplementedError


class TabularDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        target: pd.DataFrame | pd.Series,
    ):
        self.data = data.reset_index(drop=True)
        self.target = target.reset_index(drop=True)

        if len(self.data) != len(self.target):
            raise ValueError("data and target must have the same length")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.data[key]

        if isinstance(
            key,
            (int, np.integer, slice, np.ndarray, list),
        ):
            return (
                self.data.iloc[key],
                self.target.iloc[key],
            )

        raise TypeError(f"Unsupported index type: {type(key)}")


class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            np.random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            yield self.dataset[indices[start : start + self.batch_size]]
