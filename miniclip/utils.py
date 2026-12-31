import random
import numpy as np
import torch
from omegaconf import OmegaConf


def set_seed(seed: int) -> None:
    """
    Sets random seeds for reproducibility across Python, NumPy, and PyTorch.

    Args:
        - seed: integer value used to initialize all random number generators

    Notes:
        - Sets the Python random seed.
        - Sets the NumPy random seed.
        - Sets the PyTorch CPU random seed.
        - Sets the random seed for all available CUDA devices.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, opt) -> torch.optim.AdamW:
    """
    Builds an AdamW optimizer with separate parameter groups.

    Divides trainable model parameters into weight-decay, no-weight-decay,
    and logit-scale groups. The peak learning rate is scaled according
    to the batch size.

    Args:
        - model: model whose trainable parameters will be optimized
        - opt: configuration object containing training and data settings
               opt.train provides learning rates, weight decay, betas,
               and epsilon
               opt.data provides the batch size

    Returns:
        - optimizer: configured AdamW optimizer

    Notes:
        - decay: parameters that receive weight decay
        - no_decay: parameters excluded from weight decay
        - scale: logit_scale parameters with a separate learning rate
        - peak_lr: batch-size-scaled learning rate
                    (float, scalar)
        - Parameters with requires_grad=False are excluded.
        - Parameters with ndim <= 1 or names containing "x_cls",
          "pos_embed", or "token_embedding" are excluded from weight decay.
        - The logit_scale parameter group uses opt.train.logit_scale_lr.
    """
    t, d = opt.train, opt.data

    decay, no_decay, scale = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "logit_scale" in name:
            scale.append(p)
        elif p.ndim <= 1 or any(k in name for k in ["x_cls", "pos_embed", "token_embedding"]):
            no_decay.append(p)
        else:
            decay.append(p)

    peak_lr = t.lr * d.batch_size / 256

    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": t.weight_decay},
         {"params": no_decay, "weight_decay": 0.0},
         {"params": scale, "weight_decay": 0.0, "lr": t.logit_scale_lr}],
        lr=peak_lr, betas=tuple(t.betas), eps=t.eps,
    )

    print(f"peak_lr={peak_lr:.2e}")

    return optimizer


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    opt,
    metric_name: str,
    best_metric: float
) -> None:
    """
    Saves a training checkpoint containing model and training state.

    Stores model parameters, optimizer state, scheduler state, current
    epoch, evaluation metric information, configuration, and dataset
    normalization statistics.

    Args:
        - path: destination file path for the checkpoint
        - model: model whose state dictionary will be saved
        - optimizer: optimizer whose state dictionary will be saved
        - scheduler: learning-rate scheduler whose state will be saved
        - epoch: current training epoch
        - opt: configuration object containing model, training, and data
               settings
        - metric_name: name of the evaluation metric used to track progress
        - best_metric: best recorded value of the selected evaluation metric

    Notes:
        - The configuration is converted to a standard Python container
          using OmegaConf.to_container with resolve=True.
        - mean and std are stored as lists for later image denormalization.
        - The checkpoint is saved using torch.save.
    """
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "metric_name": metric_name,
        "best_metric": best_metric,
        "config": OmegaConf.to_container(opt, resolve=True),
        "mean": list(opt.data.mean),
        "std": list(opt.data.std),
    }, path)