import json
import numpy as np
from abc import abstractmethod

class Dataset:
    @abstractmethod
    def __len(self):
        raise NotImplementedError
    
    @abstractmethod
    def __getitem__(self, key):
        raise NotImplementedError
    
    @abstractmethod
    def append_column(self, name: str, value):
        raise NotImplementedError

    @abstractmethod
    def remove_column(self, name: str):
        raise NotImplementedError

class MushroomsDataset(Dataset):
    def __init__(self, path: str = "./data/raw/agaricus-lepiota.data"):
        import pandas as pd
        self.columns = [
                    "class",
                    "cap-shape",
                    "cap-surface",
                    "cap-color",
                    "bruises",
                    "odor",
                    "gill-attachment",
                    "gill-spacing",
                    "gill-size",
                    "gill-color",
                    "stalk-shape",
                    "stalk-root",
                    "stalk-surface-above-ring",
                    "stalk-surface-below-ring",
                    "stalk-color-above-ring",
                    "stalk-color-below-ring",
                    "veil-type",
                    "veil-color",
                    "ring-number",
                    "ring-type",
                    "spore-print-color",
                    "population",
                    "habitat",
                ]
        self.data = pd.read_csv(path, header=None, names=self.columns)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.data[key]
        elif isinstance(key, int):
            return self.data.iloc[key]
        raise NotImplementedError

class MushroomLoader:
    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool=False, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        ids = np.array(self.dataset.data.index)
        if self.shuffle:
            np.random.shuffle(ids)
        
        batches_indexes = [[i * self.batch_size, self.batch_size * (i + 1)] for i in range(len(self.dataset)) // self.batch_size]
        last = len(self.dataset) - len(self.dataset) % self.batch_size
        if not self.drop_last and last != len(self.dataset):
            batches_indexes.append([last, len(self.dataset)])

        for ind in batches_indexes:
            yield self.dataset[ids[ind[0]:ind[1]]]
        

class TextDataset:
    def __init__(
        self,
        text: str,
        context_length: int,
    ):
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
        return len(self.tokens) - self.context_length

    def __getitem__(self, idx):
        x = self.tokens[
            idx:idx + self.context_length
        ]

        y = self.tokens[
            idx + 1:idx + self.context_length + 1
        ]

        return x, y


class WaifuDataset(TextDataset):
    def __init__(
        self,
        path: str,
        context_length: int,
    ):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        text = "\n".join(
            item["dialogue"]
            for item in data
        )

        super().__init__(
            text=text,
            context_length=context_length,
        )


