from types import SimpleNamespace

import numpy as np
import pytest

from nn_from_scratch.lab6 import train


@pytest.mark.parametrize("loss", ["mse", "huber"])
def test_evaluation_loss_is_independent_of_batch_size(monkeypatch, loss):
    monkeypatch.setattr(train, "collate_graphs", lambda graphs, *_: {"y": graphs})

    class ZeroModel:
        def eval(self):
            pass

        def __call__(self, batch):
            return np.zeros((len(batch["y"]), 1)), None

    graphs = [0.0, 0.0, 3.0]
    args = SimpleNamespace(cutoff=4, loss=loss, huber_delta=0.05, batch_size=3)
    _, _, full_loss = train.evaluate(ZeroModel(), graphs, np.arange(3), args, None, None, 0, 1)
    args.batch_size = 2
    _, _, partial_loss = train.evaluate(ZeroModel(), graphs, np.arange(3), args, None, None, 0, 1)
    assert partial_loss == pytest.approx(full_loss)
