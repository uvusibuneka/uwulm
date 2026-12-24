from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .data import TARGET_COLUMN


def save_loss_plot(history: pd.DataFrame, path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="train")
    plt.plot(history["epoch"], history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_overall_loss_plot(history: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = history.groupby(["model", "epoch"])[["train_loss", "val_loss"]].mean().reset_index()
    plt.figure(figsize=(10, 6))

    for model in summary["model"].unique():
        model_history = summary[summary["model"] == model]
        plt.plot(
            model_history["epoch"],
            model_history["train_loss"],
            linestyle="-",
            label=f"{model} train",
        )
        plt.plot(
            model_history["epoch"], model_history["val_loss"], linestyle="--", label=f"{model} val"
        )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Recurrent CCV Training Curves")
    plt.grid(alpha=0.3)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def roc_points(y_true_binary, scores):
    y_true_binary = np.asarray(y_true_binary, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)
    y_sorted = y_true_binary[order]
    scores_sorted = scores[order]
    positives = max(int(y_sorted.sum()), 1)
    negatives = max(int(len(y_sorted) - y_sorted.sum()), 1)
    tpr = [0.0]
    fpr = [0.0]
    thresholds = [float("inf")]
    tp = 0
    fp = 0
    last_score = None

    for label, score in zip(y_sorted, scores_sorted):
        if last_score is not None and score != last_score:
            tpr.append(tp / positives)
            fpr.append(fp / negatives)
            thresholds.append(float(last_score))

        if label == 1:
            tp += 1
        else:
            fp += 1

        last_score = score

    tpr.append(tp / positives)
    fpr.append(fp / negatives)
    thresholds.append(float(last_score) if last_score is not None else float("-inf"))
    return np.asarray(fpr), np.asarray(tpr), np.asarray(thresholds)


def auc_trapezoid(fpr, tpr):
    order = np.argsort(fpr)
    sorted_fpr = fpr[order]
    sorted_tpr = tpr[order]
    widths = np.diff(sorted_fpr)
    heights = (sorted_tpr[:-1] + sorted_tpr[1:]) * 0.5
    return float(np.sum(widths * heights))


def save_roc_plot(predictions: pd.DataFrame, output_dir: Path, contract_kwh: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    y_binary = (predictions["true"].to_numpy(dtype=float) > contract_kwh).astype(int)
    roc_rows = []
    plt.figure(figsize=(7, 6))

    for column in [c for c in predictions.columns if c.startswith("pred_")]:
        fpr, tpr, thresholds = roc_points(y_binary, predictions[column].to_numpy(dtype=float))
        auc_value = auc_trapezoid(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{column} AUC={auc_value:.3f}")
        roc_rows.extend(
            {
                "model": column.removeprefix("pred_"),
                "fpr": float(x),
                "tpr": float(y),
                "threshold": float(threshold),
                "auc": auc_value,
            }
            for x, y, threshold in zip(fpr, tpr, thresholds)
        )

    plt.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC for high-load event Usage_kWh > {contract_kwh:g}")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()
    pd.DataFrame(roc_rows).to_csv(output_dir / "roc_curve.csv", index=False)


def save_cv_plot(predictions, output_path):
    fig = go.Figure()
    columns = ["true"] + [c for c in predictions if c.startswith("pred_")]

    for column in columns:
        fig.add_scatter(
            x=predictions["ccv_step"],
            y=predictions[column],
            mode="lines",
            name=column,
            customdata=predictions[["date_label", "fold", "val_label"]],
            hovertemplate="date=%{customdata[0]}<br>fold=%{customdata[1]}<br>"
            "val=%{customdata[2]}<br>%{y:.3f}<extra></extra>",
        )

    fig.update_layout(
        title="Lab 3 validation predictions",
        xaxis_title="CCV step",
        yaxis_title="Usage_kWh",
        hovermode="x unified",
    )
    fig.write_html(output_path)


def save_usage_plots(data, predictions, path):
    usage = data[TARGET_COLUMN]
    for name, group in [
        ("date", usage.index.date),
        ("month", usage.index.month),
        ("hour", usage.index.hour),
    ]:
        plt.figure(figsize=(10, 4))
        usage.groupby(group).mean().plot()
        plt.xlabel(name)
        plt.ylabel(TARGET_COLUMN)
        plt.tight_layout()
        plt.savefig(path / f"usage_by_{name}.png", dpi=150)
        plt.close()

    for column in [c for c in predictions if c.startswith("pred_")]:
        plt.figure(figsize=(10, 4))
        plt.plot(predictions["ccv_step"], predictions["true"], label="true", alpha=0.7)
        plt.plot(predictions["ccv_step"], predictions[column], label=column, alpha=0.7)
        plt.xlabel("CCV step")
        plt.ylabel(TARGET_COLUMN)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path / f"pred_vs_true_{column}.png", dpi=150)
        plt.close()
