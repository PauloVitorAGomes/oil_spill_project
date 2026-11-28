"""Painéis de inspeção: imagem dB, máscara, predição e mapa de incerteza."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_COLORS = np.array([
    [0, 0, 0],        # mar
    [255, 60, 20],    # oleo
    [255, 220, 0],    # look_alike
    [60, 140, 255],   # navio
    [80, 200, 80],    # terra
], dtype=np.uint8)


def colorize(class_map, num_classes=5):
    rgb = np.zeros((*class_map.shape, 3), dtype=np.uint8)
    for i in range(min(num_classes, len(CLASS_COLORS))):
        rgb[class_map == i] = CLASS_COLORS[i]
    return rgb


def save_panel(path, image, mask=None, pred=None, uncertainty=None, title=""):
    n = 2 + (mask is not None) + (uncertainty is not None)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    axes = np.atleast_1d(axes)
    i = 0

    axes[i].imshow(image, cmap="gray")
    axes[i].set_title("SAR (dB)")
    i += 1

    if mask is not None:
        axes[i].imshow(colorize(mask))
        axes[i].set_title("Máscara")
        i += 1

    if pred is not None:
        axes[i].imshow(colorize(pred))
        axes[i].set_title("Predição")
        i += 1

    if uncertainty is not None:
        im = axes[i].imshow(uncertainty, cmap="magma", vmin=0, vmax=1)
        axes[i].set_title("Incerteza")
        plt.colorbar(im, ax=axes[i], fraction=0.046)
        i += 1

    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path