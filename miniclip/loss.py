
import torch


def clip_loss(sim: torch.Tensor) -> torch.Tensor:
    """
    Computes the symmetric CLIP contrastive loss.

    Calculates image-to-text and text-to-image cross-entropy losses
    and averages them into a single loss value.

    Args:
        - sim: similarity matrix between image and text embeddings
               (Tensor, shape: [B, B])
               B: batch size
               Each entry sim[i, j] represents the similarity
               between image i and text j.

    Returns:
        - loss: average symmetric contrastive loss
                (scalar Tensor, shape: [])

    Notes:
        - labels: ground-truth matching indices (Tensor, shape: [B])
        - sim: image-to-text similarity matrix
        - sim.T: text-to-image similarity matrix
        - The loss is the average of both retrievals.
    """

    B = sim.size(0)

    labels = torch.arange(B, device=sim.device)

    return (torch.nn.functional.cross_entropy(sim, labels) + 
            torch.nn.functional.cross_entropy(sim.T, labels))/2
