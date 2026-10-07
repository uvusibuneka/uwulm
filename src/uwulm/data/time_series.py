import json

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod

class Dataset(ABC):
    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, key):
        raise NotImplementedError

    def append_column(self, name: str, value):
        raise NotImplementedError

    def remove_column(self, name: str):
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
            raise ValueError(
                "data and target must have the same length"
            )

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

        raise TypeError(
            f"Unsupported index type: {type(key)}"
        )

    def append_column(self, name: str, value):
        self.data[name] = value

    def remove_column(self, name: str):
        self.data = self.data.drop(columns=[name])

class DataLoader:
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
    ):
        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        n = len(self.dataset)

        if self.drop_last:
            return n // self.batch_size

        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        ids = np.arange(len(self.dataset))

        if self.shuffle:
            np.random.shuffle(ids)

        for start in range(
            0,
            len(ids),
            self.batch_size,
        ):
            end = start + self.batch_size

            if end > len(ids) and self.drop_last:
                break

            batch_ids = ids[start:end]

            yield self.dataset[batch_ids]


MushroomsDataset = TabularDataset
MushroomLoader = DataLoader

class TextDataset(Dataset):
    def __init__(
        self,
        text: str,
        context_length: int,
    ):
        if context_length <= 0:
            raise ValueError(
                "context_length must be positive"
            )

        self.context_length = context_length

        self.vocab = sorted(set(text))

        self.stoi = {
            char: idx
            for idx, char in enumerate(self.vocab)
        }

        self.itos = {
            idx: char
            for char, idx in self.stoi.items()
        }

        self.tokens = np.array(
            [self.stoi[c] for c in text],
            dtype=np.int64,
        )

    @property
    def vocab_size(self):
        return len(self.vocab)

    def __len__(self):
        return max(
            0,
            len(self.tokens) - self.context_length,
        )

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            idx = int(key)

            x = self.tokens[
                idx:
                idx + self.context_length
            ]

            y = self.tokens[
                idx + 1:
                idx + self.context_length + 1
            ]

            return x, y

        if isinstance(key, (slice, np.ndarray, list)):
            if isinstance(key, slice):
                indices = np.arange(len(self))[key]
            else:
                indices = np.asarray(key)

            xs = []
            ys = []

            for idx in indices:
                x, y = self[int(idx)]
                xs.append(x)
                ys.append(y)

            return np.stack(xs), np.stack(ys)

        raise TypeError(
            f"Unsupported index type: {type(key)}"
        )


class WaifuDataset(TextDataset):
    def __init__(
        self,
        path: str,
        context_length: int,
    ):
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        text = "\n".join(
            item["dialogue"]
            for item in data
        )

        super().__init__(
            text=text,
            context_length=context_length,
        )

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

