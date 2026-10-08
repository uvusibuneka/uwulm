import numpy as np
import pandas as pd

from ..core.datasets import Dataset


class SequenceDataset(Dataset):
    """Pre-built (x, y) sequence arrays with optional missing target."""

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


class TimeSeriesDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        target: pd.Series,
        context_length: int,
    ):
        self.data = data.reset_index(drop=True)
        self.target = target.reset_index(drop=True)
        self.context_length = context_length

    def __len__(self):
        return (
            len(self.data)
            - self.context_length
        )

    def _get_single(self, idx):
        idx = int(idx)

        if idx < 0:
            idx += len(self)

        start = idx
        end = idx + self.context_length

        x = self.data.iloc[
            start:end
        ].to_numpy(
            dtype=np.float32
        )

        y = np.float32(
            self.target.iloc[end]
        )

        return x, y

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self._get_single(key)

        if isinstance(key, slice):
            indices = np.arange(len(self))[key]

        elif isinstance(key, (np.ndarray, list)):
            indices = np.asarray(key)

        else:
            raise TypeError(
                f"Unsupported index type: {type(key)}"
            )

        xs = []
        ys = []

        for idx in indices:
            x, y = self._get_single(idx)

            xs.append(x)
            ys.append(y)

        if len(xs) == 0:
            return (
                np.empty(
                    (
                        0,
                        self.context_length,
                        self.data.shape[1],
                    ),
                    dtype=np.float32,
                ),
                np.empty(
                    (0,),
                    dtype=np.float32,
                ),
            )

        return (
            np.stack(xs),
            np.asarray(
                ys,
                dtype=np.float32,
            ),
        )

    def append_column(self, name: str, value):
        self.data[name] = value

    def remove_column(self, name: str):
        self.data = self.data.drop(
            columns=[name]
        )



class CircularTimeSeriesSplit:
    def __init__(
        self,
        train_window: int,
        val_window: int,
        step: int,
    ):
        self.train_window = train_window
        self.val_window = val_window
        self.step = step

    def split(self, data):
        n = len(data)
        for val_start in range(
            0,
            n,
            self.step,
        ):
            train_start = (
                val_start
                - self.train_window
            )

            train_indices = (
                np.arange(
                    train_start,
                    val_start,
                )
                % n
            )

            val_indices = (
                np.arange(
                    val_start,
                    val_start + self.val_window,
                )
                % n
            )

            yield (
                train_indices,
                val_indices,
            )

