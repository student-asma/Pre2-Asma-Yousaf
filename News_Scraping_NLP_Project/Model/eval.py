"""
Evaluation Metrics & Visualization Utilities (Model/eval.py)
Computes Accuracy, Macro-F1, Weighted-F1, Precision, Recall, Per-Class Report,
Confusion Matrix, and plots Comparison Charts & Heatmaps.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: Dict[int, str],
) -> Dict[str, Any]:
    """Computes full multi-class classification metrics and per-class breakdown."""
    label_ids = sorted(int(k) for k in id2label.keys())
    target_names = [str(id2label[i]) for i in label_ids]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "per_class_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "label_names": target_names,
    }


def plot_confusion_matrix_heatmap(
    cm: List[List[int]],
    label_names: List[str],
    title: str = "Step 9: Held-Out Test Set Confusion Matrix (Counts & % Recall)",
    save_path: Optional[Path] = None,
) -> None:
    """Plots and saves a publication-grade Row-Normalized Recall (%) Confusion Matrix with Counts & %."""
    cm_arr = np.array(cm, dtype=np.int64)
    row_sums = np.clip(cm_arr.sum(axis=1, keepdims=True), 1, None)
    cm_pct = (cm_arr / row_sums) * 100.0

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

    plt.figure(figsize=(11, 8.5))
    ax = sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        xticklabels=label_names,
        yticklabels=label_names,
        cbar_kws={"label": "Row-Normalized Recall (%)"},
        annot_kws={"size": 9},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Category", fontsize=11, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path), dpi=200, bbox_inches="tight")
    plt.show()


def plot_model_comparison(
    comparison_results: List[Dict[str, Any]],
    save_path: Optional[Path] = None,
) -> None:
    """Plots side-by-side Validation Accuracy and Macro-F1 across all Encoder models."""
    names = [r["pretrained_name"] for r in comparison_results]
    accs = [r["best_val_accuracy"] * 100.0 for r in comparison_results]
    f1s = [r["best_val_macro_f1"] * 100.0 for r in comparison_results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, accs, width, label="Val Accuracy (%)", color="#2563eb")
    bars2 = ax.bar(x + width / 2, f1s, width, label="Val Macro-F1 (%)", color="#16a34a")

    ax.set_ylabel("Score (%)")
    ax.set_title("Encoder-Only Transformer Comparison (Validation Set)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", fontsize=9)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path), dpi=180, bbox_inches="tight")
    plt.show()
