from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from mkl_svm_vision.utils.io import ensure_dir


def plot_confusion_matrix(
    matrix: np.ndarray,
    label_names: Sequence[str],
    title: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_kernel_weights(weights: dict[str, float], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    names = list(weights.keys())
    values = [weights[name] for name in names]

    plt.figure(figsize=(8, 4))
    sns.barplot(x=names, y=values, palette="crest")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Weight")
    plt.title("MKL Kernel Weights")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_baseline_scores(names: Sequence[str], scores: Sequence[float], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    plt.figure(figsize=(7, 4))
    sns.barplot(x=list(names), y=list(scores), palette="viridis")
    plt.ylabel("Macro-F1")
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

