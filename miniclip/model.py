import torch, torch.nn as nn
import math
from .vision import VisionTower
from .text import TextTower


class CLIP(nn.Module):
    """
    Combines a vision encoder and a text encoder, normalizes their output
    embeddings, and computes image-text similarity matrix.

    Attributes:
        - vision: vision encoder
        - text: text encoder
        - logit_scale: learnable log-scale parameter to scale
                       image-text similarity matrix (Tensor, shape: [])
    """

    def __init__(self, vision: nn.Module, text: nn.Module) -> None:
        """
        Initializes the CLIP model.

        Args:
            - vision: vision encoder module
            - text: text encoder module

        Notes:
            - Initializes the learnable logit scale with log(1 / 0.07).
            - Applies weight initialization to all applicable submodules.
        """
        super().__init__()

        self.vision = vision
        self.text = text

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initializes the weights of linear and embedding layers.

        Args:
            - module: module whose weights may be initialized
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.trunc_normal_(module.weight, mean=0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def encode_image(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Encodes images into normalized feature embeddings.

        Args:
            - imgs: input image batch
                    (Tensor, shape: [B, C, H, W])
                    B: batch size
                    C: number of image channels
                    H: image height
                    W: image width

        Returns:
            - image_features: L2-normalized image embeddings
                              (Tensor, shape: [B, D])
                              D: projection dimension
        """
        return torch.nn.functional.normalize(self.vision(imgs), p=2.0, dim=-1)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Encodes text tokens into normalized feature embeddings.

        Args:
            - tokens: input token batch
                      (Tensor, shape: [B, L])
                      B: batch size
                      L: sequence length

        Returns:
            - text_features: L2-normalized text embeddings
                             (Tensor, shape: [B, D])
                             D: projection dimension
        """
        return torch.nn.functional.normalize(self.text(tokens), p=2.0, dim=-1)

    def forward(
        self,
        imgs: torch.Tensor,
        tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes scaled image-text similarity matrix.

        Args:
            - imgs: input image batch
                    (Tensor, shape: [B, C, H, W])
            - tokens: input token batch
                      (Tensor, shape: [B, L])

        Returns:
            - similarities: scaled image-text similarity matrix
                            (Tensor, shape: [B, B])
                            Each entry [i, j] represents the similarity
                            between image i and text j.

        Notes:
            - Image and text embeddings are L2-normalized.
            - Similarities are computed using matrix multiplication.
            - The similarity matrix is scaled by exp(logit_scale).
        """
        return (self.encode_image(imgs) @ self.encode_text(tokens).T) * self.logit_scale.exp()


def build_model(opt) -> CLIP:
    """
    Builds a CLIP model from the provided configuration.

    Args:
        - opt: configuration object containing data and model settings
               opt.data provides image input settings
               opt.model provides projection dimension and encoder settings

    Returns:
        - model: initialized CLIP model containing vision and text encoders
    """
    d, m = opt.data, opt.model

    vision = VisionTower(input_size=d.input_size, in_channels=d.in_channels,
                         dim_proj=m.dim_proj, **m.vision)
    text = TextTower(dim_proj=m.dim_proj, **m.text)

    return CLIP(vision, text)