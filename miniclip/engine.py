
import torch
from torch.utils.data import DataLoader
import math


def topk_recall(similarities: torch.Tensor, target_indices: torch.Tensor, k: int) -> tuple[torch.Tensor, int]:
    """
    Computes the number of samples for which at least one ground-truth index
    appears among the top-k predicted indices.

    Args:
        - similarities: similarity matrix (Tensor, shape: [n, num_items])
        - target_indices: ground-truth indices (Tensor, shape: [n] or [n, m])
        - k: number of top predictions to consider (int)

    Returns:
        - hits: number of samples with at least one correct ground-truth index
          among the top-k predicted indices (scalar Tensor)
        - num_samples: total number of samples (int)
    """
    if target_indices.ndim == 1:
        target_indices = target_indices.unsqueeze(1)          # (n,) -> (n, 1)
    topk = similarities.topk(k, dim=1).indices                # (n, k)
    hit = (topk.unsqueeze(2) == target_indices.unsqueeze(1))  # (n, k, m)
    return hit.any(2).any(1).sum(), target_indices.size(0)


def train_one_epoch(
    model,
    train_loader: DataLoader,
    criterion,
    optimizer,
    scheduler,
    device: torch.device,
    grad_clip: float | None = None,
    amp: str | None = None
) -> dict[str, float]:
    """
    Trains the model for one epoch using contrastive learning on image-text pairs.

    Uses automatic mixed precision (AMP) when enabled and computes
    image-to-text and text-to-image Recall@1 during training.

    Args:
        - model: image-text model containing vision and text encoders
        - train_loader: training DataLoader providing image and token pairs
        - criterion: contrastive loss function
        - optimizer: optimizer used to update model parameters
        - scheduler: learning rate scheduler
        - device: torch.device, e.g. CPU or CUDA
        - grad_clip: maximum gradient norm. None disables gradient clipping
        - amp: mixed precision mode, either "bf16", "fp16", or None

    Returns:
        - metrics: dictionary containing training metrics (dict[str, float])
            - loss: average training loss
            - batch_r1_i2t: image-to-text Recall@1 (%)
            - batch_r1_t2i: text-to-image Recall@1 (%)
            - lr: current learning rate
            - logit_scale: exponential of the learned logit scale
            - logit_scale_lr: learning rate of the logit scale parameter
            - gn: average gradient norm

    Notes:
        - Images have shape (batch_size, 3, H, W).
        - Tokens have shape (batch_size, context_length).
        - Image and text features have shape (batch_size, feature_dim).
        - Logits have shape (batch_size, batch_size).
        - Only one caption per image is used during training.
    """

    model.train()

    use_amp = device.type == "cuda" and amp in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(use_amp and amp == "fp16"))
    
    batch_r1_i2t = torch.zeros((), device=device, dtype=torch.long)
    batch_r1_t2i = torch.zeros((), device=device, dtype=torch.long)
    
    total = 0
    step = 0

    total_loss = torch.zeros((), device=device, dtype=torch.float)
    total_gn = torch.zeros((), device=device, dtype=torch.float)
    
    for images, tokens in train_loader:
        
        optimizer.zero_grad(set_to_none=True)

        images = images.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            img_f = model.vision(images)          
            txt_f = model.text(tokens)

        img_f = torch.nn.functional.normalize(img_f.float(), p=2.0, dim=-1)
        txt_f = torch.nn.functional.normalize(txt_f.float(), p=2.0, dim=-1)
        
        logits_per_image = (img_f @ txt_f.T) * model.logit_scale.exp()

        loss = criterion(logits_per_image)

        targets = torch.arange(logits_per_image.size(0), device=device).unsqueeze(1)

        r1_i2t, n = topk_recall(logits_per_image.detach(), targets, 1)
        r1_t2i, n = topk_recall((logits_per_image.T).detach(), targets, 1)

        total_loss += loss.detach() * n

        batch_r1_i2t += r1_i2t
        batch_r1_t2i += r1_t2i
        total += n

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip if grad_clip else float("inf"))
        total_gn += gn.detach()

        step += 1

        scaler.step(optimizer)
        scaler.update()

        scheduler.step()

        with torch.no_grad():
            model.logit_scale.clamp_(0, math.log(100))

    return {"loss": total_loss.item()/total,
            "batch_r1_i2t": batch_r1_i2t.item()/total * 100, "batch_r1_t2i": batch_r1_t2i.item()/total * 100,
            "lr": optimizer.param_groups[0]["lr"], "logit_scale": model.logit_scale.exp().item(), 
            "logit_scale_lr": optimizer.param_groups[-1]["lr"], "gn": total_gn.item()/step}


def evaluate(
    model,
    loader: DataLoader,
    device: torch.device
) -> dict[str, float]:
    """
    Evaluates the image-text model using image-to-text and text-to-image retrieval.

    Computes Recall@1, Recall@5, Recall@10 for both image-to-text and text-to-image 
    retrieval, and the sum of these six recall metrics (rsum).

    Args:
        - model: image-text model containing image and text encoders
        - loader: validation or test DataLoader (DataLoader)
        - device: computation device (torch.device, e.g. CPU or CUDA)

    Returns:
        - metrics: dictionary containing evaluation metrics (dict[str, float])
            - r1_i2t: image-to-text Recall@1 (%)
            - r5_i2t: image-to-text Recall@5 (%)
            - r10_i2t: image-to-text Recall@10 (%)
            - r1_t2i: text-to-image Recall@1 (%)
            - r5_t2i: text-to-image Recall@5 (%)
            - r10_t2i: text-to-image Recall@10 (%)
            - rsum: sum of all six recall metrics (%) (range: 0–600)

    Notes:
        - Images have shape (batch_size, 3, H, W).
        - Tokens have shape (batch_size, num_captions, context_length).
        - Tokens are reshaped to (batch_size * num_captions, context_length).
        - Image features have shape (num_images, feature_dim).
        - Text features have shape (num_images * num_captions, feature_dim).
        - sim_i2t has shape (num_images, num_images * num_captions).
        - sim_t2i has shape (num_images * num_captions, num_images).
    """
    
    model.eval()

    image_chunks, text_chunks = [], []

    with torch.no_grad():
        for images, tokens in loader:

            tokens = tokens.reshape(tokens.size(0)*tokens.size(1), -1)

            images = images.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            
            image_chunks.append(model.encode_image(images))
            text_chunks.append(model.encode_text(tokens))

        image_features = torch.concat(image_chunks, dim=0)
        text_features = torch.concat(text_chunks, dim=0)

        sim_i2t = image_features @ text_features.T
        sim_t2i = sim_i2t.T

        num_img = sim_i2t.size(0)
        
        num_cap_per_img = sim_i2t.size(1) // num_img

        targets_t2i = torch.arange(num_img, device=device).repeat_interleave(num_cap_per_img)
        targets_i2t = torch.arange(num_cap_per_img*num_img, device=device).view(num_img, num_cap_per_img)

        r1_t2i, n_t2i = topk_recall(sim_t2i,  targets_t2i, 1)
        r1_t2i = r1_t2i/n_t2i

        r1_i2t, n_i2t = topk_recall(sim_i2t, targets_i2t, 1)
        r1_i2t = r1_i2t/n_i2t

        r5_t2i, _ = topk_recall(sim_t2i,  targets_t2i, 5)
        r5_i2t, _ = topk_recall(sim_i2t,  targets_i2t, 5)
        r5_t2i, r5_i2t = r5_t2i/n_t2i, r5_i2t/n_i2t
        
        r10_t2i, _ = topk_recall(sim_t2i,  targets_t2i, 10)
        r10_i2t, _ = topk_recall(sim_i2t,  targets_i2t, 10)
        r10_t2i, r10_i2t = r10_t2i/n_t2i, r10_i2t/n_i2t
        
        rsum = r1_i2t + r5_i2t + r10_i2t + r1_t2i + r5_t2i + r10_t2i

    return {"r1_i2t": r1_i2t.item() * 100,
            "r5_i2t": r5_i2t.item() * 100,
            "r10_i2t": r10_i2t.item() * 100,
            "r1_t2i": r1_t2i.item() * 100,
            "r5_t2i": r5_t2i.item() * 100,
            "r10_t2i": r10_t2i.item() * 100,
            "rsum": rsum.item() * 100}
