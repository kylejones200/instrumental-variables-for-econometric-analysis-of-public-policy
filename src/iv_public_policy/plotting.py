"""Correlation-matrix figure from the article's exploratory data analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLE_FILE = Path(__file__).with_name("article.mplstyle")  # shared Medium companion style

CORRELATION_LIMIT = 1.0  # colour scale spans the full correlation range [-1, 1]
ANNOTATION_DECIMALS = 2  # decimals in each heatmap cell, as seaborn's annot default shows
FIGSIZE_INCHES = (6.0, 5.0)  # square-ish canvas for a 3x3 heatmap with colour bar
PNG_METADATA = {"Software": None}  # drop the version tag so reruns give identical files


def plot_correlation_matrix(correlation: pd.DataFrame, output_path: Path) -> Path:
    """Draw an annotated correlation heatmap and save it.

    Args:
        correlation: Square correlation matrix.
        output_path: PNG file to write.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=FIGSIZE_INCHES)
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-CORRELATION_LIMIT, vmax=CORRELATION_LIMIT)
    labels = list(correlation.columns)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = correlation.iloc[row, col]
            ax.text(col, row, f"{value:.{ANNOTATION_DECIMALS}f}", ha="center", va="center")
    ax.set_title("Correlation Matrix")
    fig.colorbar(image, ax=ax)
    fig.savefig(output_path, metadata=PNG_METADATA)
    plt.close(fig)
    return output_path
