from abc import ABC, abstractmethod
import numpy as np


class Metric(ABC):
    @abstractmethod
    def update(self, logits, targets):
        pass

    @abstractmethod
    def compute(self):
        pass

    @abstractmethod
    def reset(self):
        pass

class BinaryMetric(Metric):
    def __init__(self):
        self.reset()

    def update(self, logits, targets):
        predictions = logits.data.argmax(axis=1)
        targets = np.asarray(targets)

        self.tp += np.sum((predictions == 1) & (targets == 1))
        self.fp += np.sum((predictions == 1) & (targets == 0))
        self.tn += np.sum((predictions == 0) & (targets == 0))
        self.fn += np.sum((predictions == 0) & (targets == 1))

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

class Accuracy(BinaryMetric):
    def compute(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn

        if total == 0:
            return 0.0

        return (self.tp + self.tn) / total


class Precision(BinaryMetric):
    def compute(self) -> float:
        denominator = self.tp + self.fp

        if denominator == 0:
            return 0.0

        return self.tp / denominator


class Recall(BinaryMetric):
    def compute(self) -> float:
        denominator = self.tp + self.fn

        if denominator == 0:
            return 0.0

        return self.tp / denominator


class F1Score(BinaryMetric):
    def compute(self) -> float:
        denominator = 2 * self.tp + self.fp + self.fn

        if denominator == 0:
            return 0.0

        return 2 * self.tp / denominator