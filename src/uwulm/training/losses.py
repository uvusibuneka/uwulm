import numpy as np

class LossValue:
    def __init__(self, value: float, backward_fn):
        self.value = value
        self._backward_fn = backward_fn

    def item(self):
        return self.value

    def backward(self):
        self.backward_fn()

class CrossEntropyLoss:
    def __init__(self):
        pass

    def forward(self, logits: np.ndarray, targets: np.ndarray):
        pass
