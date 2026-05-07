"""Plotting helpers (matplotlib only)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def save_fig(fig: plt.Figure, path: str | Path, dpi: int = 300) -> None:
    """Save figure as both PNG and PDF."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p.with_suffix(".png")), dpi=dpi, bbox_inches="tight")
    fig.savefig(str(p.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot to %s (.png + .pdf)", p.stem)


def grouped_bar_chart(
    groups: list[str],
    series: dict[str, list[float]],
    ylabel: str,
    title: str,
    path: str | Path,
    yerr: Optional[dict[str, list[float]]] = None,
) -> None:
    """Draw a grouped bar chart and save."""
    n_groups = len(groups)
    n_series = len(series)
    x = np.arange(n_groups)
    width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=(max(6, n_groups * 1.5), 5))
    for i, (label, values) in enumerate(series.items()):
        err = yerr[label] if yerr and label in yerr else None
        ax.bar(x + i * width, values, width, label=label, yerr=err, capsize=3)

    ax.set_xticks(x + width * (n_series - 1) / 2)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, path)


def heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    path: str | Path,
    fmt: str = ".2f",
) -> None:
    """Draw and save an annotated heatmap."""
    fig, ax = plt.subplots(figsize=(max(5, len(col_labels)), max(4, len(row_labels))))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center", fontsize=9)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save_fig(fig, path)
