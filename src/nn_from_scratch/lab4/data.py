import gzip
from pathlib import Path

import numpy as np


def load_mnist(path=Path('data/raw')):
    def read(prefix):
        with gzip.open(path / f'{prefix}-images-idx3-ubyte.gz') as f:
            x = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        with gzip.open(path / f'{prefix}-labels-idx1-ubyte.gz') as f:
            y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
        return x.reshape(-1, 784).astype(np.float32) / 255, y.astype(np.int64)

    return read('train'), read('t10k')


NOISE_STD = 0.2


def corrupt(x, rng):
    return np.clip(x + rng.normal(0, NOISE_STD, x.shape).astype(np.float32), 0, 1)


def split_mnist(path, rng, max_train_samples):
    (images, labels), test = load_mnist(path)
    order = rng.permutation(len(images))
    val, train = order[:5000], order[5000 : 5000 + max_train_samples]
    return (images[train], labels[train]), (images[val], labels[val]), test
