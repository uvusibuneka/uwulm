import gzip

import numpy as np
import pandas as pd

from ..core.datasets import TabularDataset


class MNISTDataset(TabularDataset):
    """28x28 MNIST images as flat rows with integer class target."""


def read_idx(path, offset):
    return np.frombuffer(gzip.open(path, "rb").read(), dtype=np.uint8, offset=offset)


def load_mnist(path="./data/raw"):
    X = np.concatenate(
        [
            read_idx(f"{path}/train-images-idx3-ubyte.gz", 16).reshape(-1, 784),
            read_idx(f"{path}/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784),
        ]
    )

    y = np.concatenate(
        [
            read_idx(f"{path}/train-labels-idx1-ubyte.gz", 8),
            read_idx(f"{path}/t10k-labels-idx1-ubyte.gz", 8),
        ]
    )

    data = pd.DataFrame(X)
    data["class"] = y
    return data
