from abc import ABC, abstractmethod
from pathlib import Path

import matplotlib.pyplot as plt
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

    def plot(self, path: str):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support plotting"
        )

    def __str__(self):
        return f"{self.__class__.__name__}: {self.compute():.4f}"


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

    def __str__(self):
        return f"{self.__class__.__name__}: {self.compute():.4f}"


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


class ROCCurve(Metric):
    def __init__(self):
        self.reset()

    def update(self, logits, targets):
        logits = logits.data
        targets = np.asarray(targets)

        shifted = logits - np.max(
            logits,
            axis=1,
            keepdims=True,
        )

        exp = np.exp(shifted)

        probabilities = exp / exp.sum(
            axis=1,
            keepdims=True,
        )

        positive_scores = probabilities[:, 1]

        self.targets.extend(targets.tolist())
        self.scores.extend(positive_scores.tolist())

    def compute(self):
        targets = np.asarray(self.targets)
        scores = np.asarray(self.scores)

        thresholds = np.concatenate([
            [np.inf],
            np.sort(np.unique(scores))[::-1],
        ])

        fpr = []
        tpr = []

        for threshold in thresholds:
            predictions = scores >= threshold

            tp = np.sum(
                (predictions == 1) & (targets == 1)
            )

            fp = np.sum(
                (predictions == 1) & (targets == 0)
            )

            tn = np.sum(
                (predictions == 0) & (targets == 0)
            )

            fn = np.sum(
                (predictions == 0) & (targets == 1)
            )

            if tp + fn == 0:
                tpr_value = 0.0
            else:
                tpr_value = tp / (tp + fn)

            if fp + tn == 0:
                fpr_value = 0.0
            else:
                fpr_value = fp / (fp + tn)

            tpr.append(tpr_value)
            fpr.append(fpr_value)

        return (
            np.asarray(fpr),
            np.asarray(tpr),
            thresholds,
        )

    def plot(self, path: str):
        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fpr, tpr, _ = self.compute()

        plt.figure()

        plt.plot(
            fpr,
            tpr,
            label="ROC",
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random",
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")

        plt.legend()
        plt.grid()

        plt.savefig(
            path,
            bbox_inches="tight",
        )

        plt.close()

    def reset(self):
        self.targets = []
        self.scores = []

    def __str__(self):
        _, _, thresholds = self.compute()

        return (
            f"{self.__class__.__name__}: "
            f"{len(thresholds)} points"
        )
    