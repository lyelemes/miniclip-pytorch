import math
import torch
import matplotlib.pyplot as plt


def plot_predictions(
    images: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    classes: list[str],
    mean: list[float],
    std: list[float],
    cols: int = 4
) -> plt.Figure:
    """
    Visualizes image predictions with their ground-truth labels.

    Displays a grid of images with predicted and true class names.
    Images are denormalized before display, and prediction titles are
    green when correct and red when incorrect.

    Args:
        - images: batch of normalized images
                  (Tensor, shape: [N, 3, H, W])
                  N: number of images
                  3: RGB channels
                  H: image height
                  W: image width
                  Expected to be a CPU tensor.
        - preds: predicted class indices
                 (Tensor, shape: [N])
                 Expected to be a CPU tensor.
        - targets: ground-truth class indices
                   (Tensor, shape: [N])
                   Expected to be a CPU tensor.
        - classes: list of class names, indexed by class ID
        - mean: per-channel normalization means
                (list, length: 3)
        - std: per-channel normalization standard deviations
               (list, length: 3)
        - cols: number of columns in the image grid

    Returns:
        - fig: Matplotlib figure containing the prediction grid
    """
    n = len(images)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    axes = axes.flatten()

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    for i in range(n):
        img = (images[i] * std + mean).clamp(0, 1)           # undo Normalize
        axes[i].imshow(img.permute(1, 2, 0).numpy())          # CHW -> HWC
        axes[i].axis("off")

        pred, true = preds[i].item(), targets[i].item()
        axes[i].set_title(f"Pred: {classes[pred]}\nTrue: {classes[true]}",
                          color="green" if pred == true else "red")

    for ax in axes[n:]:                                       # hide unused cells
        ax.axis("off")

    fig.tight_layout()
    return fig