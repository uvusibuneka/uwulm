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
        raise NotImplementedError(f"{self.__class__.__name__} does not support plotting")

    def __str__(self):
        return f"{self.__class__.__name__}: {self.compute():.4f}"


# ---------------------------------------------------------------------------
# Бинарные метрики (для lab1)
# ---------------------------------------------------------------------------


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
        denom = self.tp + self.fp
        if denom == 0:
            return 0.0
        return self.tp / denom


class Recall(BinaryMetric):
    def compute(self) -> float:
        denom = self.tp + self.fn
        if denom == 0:
            return 0.0
        return self.tp / denom


class F1Score(BinaryMetric):
    def compute(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        if denom == 0:
            return 0.0
        return 2 * self.tp / denom


class ROCCurve(Metric):
    def __init__(self):
        self.reset()

    def update(self, logits, targets):
        logits = logits.data
        targets = np.asarray(targets)

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        probabilities = exp / exp.sum(axis=1, keepdims=True)

        positive_scores = probabilities[:, 1]
        self.targets.extend(targets.tolist())
        self.scores.extend(positive_scores.tolist())

    def compute(self):
        targets = np.asarray(self.targets)
        scores = np.asarray(self.scores)

        thresholds = np.concatenate([[np.inf], np.sort(np.unique(scores))[::-1]])

        fpr, tpr = [], []
        for threshold in thresholds:
            predictions = scores >= threshold
            tp = np.sum((predictions == 1) & (targets == 1))
            fp = np.sum((predictions == 1) & (targets == 0))
            tn = np.sum((predictions == 0) & (targets == 0))
            fn = np.sum((predictions == 0) & (targets == 1))

            tpr_value = tp / (tp + fn) if (tp + fn) else 0.0
            fpr_value = fp / (fp + tn) if (fp + tn) else 0.0

            tpr.append(tpr_value)
            fpr.append(fpr_value)

        return np.asarray(fpr), np.asarray(tpr), thresholds

    def plot(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fpr, tpr, _ = self.compute()
        plt.figure()
        plt.plot(fpr, tpr, label="ROC")
        plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid()
        plt.savefig(path, bbox_inches="tight")
        plt.close()

    def reset(self):
        self.targets = []
        self.scores = []

    def __str__(self):
        _, _, thresholds = self.compute()
        return f"{self.__class__.__name__}: {len(thresholds)} points"


# ---------------------------------------------------------------------------
# Многоклассовые метрики (для lab2 / MNIST)
# ---------------------------------------------------------------------------


class MulticlassConfusionMatrix(Metric):
    """Матрица неточностей K x K. Строки — истина, столбцы — предсказание."""

    def __init__(self, n_classes: int = 10):
        self.n_classes = n_classes
        self.reset()

    def update(self, logits, targets):
        predictions = logits.data.argmax(axis=1)
        targets = np.asarray(targets)

        for t, p in zip(targets, predictions):
            self.cm[int(t), int(p)] += 1

    def reset(self):
        self.cm = np.zeros((self.n_classes, self.n_classes), dtype=int)

    def compute(self):
        return self.cm

    def plot(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cm = self.cm
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)

        for i in range(self.n_classes):
            for j in range(self.n_classes):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=8,
                )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        ax.set_xticks(range(self.n_classes))
        ax.set_yticks(range(self.n_classes))
        plt.savefig(path, bbox_inches="tight")
        plt.close()

    def __str__(self):
        return f"{self.__class__.__name__}:\n{self.cm}"


class MulticlassReport(Metric):
    """
    Accuracy / Precision / Recall / F1 с усреднением macro и weighted.
    Опирается на внутреннюю матрицу неточностей.
    """

    def __init__(self, n_classes: int = 10):
        self.n_classes = n_classes
        self.reset()

    def update(self, logits, targets):
        predictions = logits.data.argmax(axis=1)
        targets = np.asarray(targets)
        for t, p in zip(targets, predictions):
            self.cm[int(t), int(p)] += 1

    def reset(self):
        self.cm = np.zeros((self.n_classes, self.n_classes), dtype=int)

    def compute(self) -> dict:
        cm = self.cm
        total = cm.sum()
        accuracy = np.trace(cm) / total if total else 0.0

        tp = np.diag(cm).astype(float)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        support = cm.sum(axis=1).astype(float)

        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(tp),
            where=(precision + recall) > 0,
        )

        # macro
        macro_precision = float(precision.mean())
        macro_recall = float(recall.mean())
        macro_f1 = float(f1.mean())

        # weighted
        w = support / support.sum() if support.sum() else np.zeros_like(support)
        weighted_precision = float((precision * w).sum())
        weighted_recall = float((recall * w).sum())
        weighted_f1 = float((f1 * w).sum())

        return {
            "accuracy": float(accuracy),
            "precision_macro": macro_precision,
            "recall_macro": macro_recall,
            "f1_macro": macro_f1,
            "precision_weighted": weighted_precision,
            "recall_weighted": weighted_recall,
            "f1_weighted": weighted_f1,
            "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(),
            "per_class_f1": f1.tolist(),
            "support": support.astype(int).tolist(),
        }

    def __str__(self):
        r = self.compute()
        return (
            f"accuracy={r['accuracy']:.4f} "
            f"f1_macro={r['f1_macro']:.4f} "
            f"f1_weighted={r['f1_weighted']:.4f}"
        )


class MulticlassROC(Metric):
    """
    ROC/AUC one-vs-rest для каждого класса.
    Хранит скоры (softmax-вероятности) и таргеты, считает AUC численно.
    """

    def __init__(self, n_classes: int = 10):
        self.n_classes = n_classes
        self.reset()

    def update(self, logits, targets):
        logits = logits.data
        targets = np.asarray(targets)

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)

        self.probs.append(probs)
        self.targets.append(targets)

    def reset(self):
        self.probs = []
        self.targets = []

    @staticmethod
    def _auc_binary(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """ROC-кривая и AUC для бинарного случая (без sklearn)."""
        thresholds = np.concatenate([[np.inf], np.sort(np.unique(scores))[::-1]])

        fpr, tpr = [], []
        for thr in thresholds:
            pred = scores >= thr
            tp = np.sum((pred == 1) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            tn = np.sum((pred == 0) & (y_true == 0))
            fn = np.sum((pred == 0) & (y_true == 1))

            tpr.append(tp / (tp + fn) if (tp + fn) else 0.0)
            fpr.append(fp / (fp + tn) if (fp + tn) else 0.0)

        fpr = np.asarray(fpr)
        tpr = np.asarray(tpr)

        auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
        return fpr, tpr, auc

    def compute(self) -> dict:
        probs = np.concatenate(self.probs, axis=0)
        targets = np.concatenate(self.targets, axis=0)

        result = {"auc_per_class": [], "fpr": [], "tpr": []}
        for c in range(self.n_classes):
            y_bin = (targets == c).astype(int)
            fpr, tpr, auc = self._auc_binary(y_bin, probs[:, c])
            result["auc_per_class"].append(auc)
            result["fpr"].append(fpr)
            result["tpr"].append(tpr)

        result["auc_macro"] = float(np.mean(result["auc_per_class"]))
        return result

    def plot(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        result = self.compute()
        plt.figure(figsize=(7, 6))

        for c in range(self.n_classes):
            plt.plot(
                result["fpr"][c],
                result["tpr"][c],
                label=f"class {c} (AUC={result['auc_per_class'][c]:.3f})",
            )

        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC one-vs-rest (macro AUC={result['auc_macro']:.4f})")
        plt.legend(loc="lower right", fontsize=8)
        plt.grid(alpha=0.3)
        plt.savefig(path, bbox_inches="tight")
        plt.close()

    def __str__(self):
        r = self.compute()
        return f"macro AUC: {r['auc_macro']:.4f}"
