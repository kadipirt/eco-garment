# app/analytics/metrics.py
import os
import json
from typing import List, Optional, Dict, Any
import numpy as np  # pyright: ignore[reportMissingImports]
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
import seaborn as sns  # pyright: ignore[reportMissingImports,reportMissingModuleSource]
from sklearn.metrics import (  # pyright: ignore[reportMissingImports]
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
)

OUTPUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "models", "metrics")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def classification_summary(y_true: List[int], y_pred: List[int], class_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Return numeric summary and classification report dict."""
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    return {"accuracy": float(acc), "per_class": report, "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(), "support": support.tolist()}

def save_summary(summary: Dict[str, Any], filename: str = "classification_report.json") -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    return path

def plot_confusion_matrix(y_true: List[int], y_pred: List[int], class_names: Optional[List[str]] = None, filename: str = "confusion_matrix.png") -> str:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(cm)*0.6), max(4, len(cm)*0.4)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    if class_names:
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names, rotation=0)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def roc_pr_curves(y_true: List[int], y_score: Optional[np.ndarray], class_names: List[str], filename_prefix: str = "roc_pr") -> Dict[str, str]:
    """
    y_score shape: (n_samples, n_classes) with probabilities.
    Returns paths to saved plots.
    """
    if y_score is None:
        raise ValueError("y_score (probabilities) required for ROC/PR curves")
    n_classes = len(class_names)
    # Binarize
    y_true_bin = np.zeros((len(y_true), n_classes))
    for i, t in enumerate(y_true):
        y_true_bin[i, t] = 1
    # Per-class ROC and PR
    roc_paths = {}
    pr_paths = {}
    # Micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    # Plot ROC
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr_micro, tpr_micro, label=f"micro-average (AUC = {roc_auc_micro:.3f})", color="navy", lw=2)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.5, label=f"{class_names[i]} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right", fontsize="small")
    roc_path = os.path.join(OUTPUT_DIR, f"{filename_prefix}_roc.png")
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    # Plot PR
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, lw=1.5, label=f"{class_names[i]} (AUC={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize="small")
    pr_path = os.path.join(OUTPUT_DIR, f"{filename_prefix}_pr.png")
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"roc": roc_path, "pr": pr_path}

def save_confusion_matrix_csv(y_true: List[int], y_pred: List[int], class_names: Optional[List[str]] = None, filename: str = "confusion_matrix.csv") -> str:
    cm = confusion_matrix(y_true, y_pred)
    header = class_names if class_names else [str(i) for i in range(cm.shape[0])]
    import csv
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + header)
        for i, row in enumerate(cm):
            writer.writerow([header[i]] + row.tolist())
    return path