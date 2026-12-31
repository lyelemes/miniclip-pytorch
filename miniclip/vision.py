import torch
import torch.nn as nn
from .layers import Encoder


class PatchEmbed(nn.Module):
    """
    Converts an input image into a sequence of patch embeddings.

    Uses a convolution with kernel size and stride equal to patch_size
    to divide the image into non-overlapping patches and project each
    patch into the embedding dimension.

    Attributes:
        - dim_emb: dimension of each patch embedding
        - conv: convolutional layer used for patch extraction and projection
    """

    def __init__(self, in_channels: int, patch_size: int, dim_emb: int) -> None:
        """
        Initializes the patch embedding layer.

        Args:
            - in_channels: number of input image channels
            - patch_size: height and width of each square image patch
            - dim_emb: output embedding dimension for each patch
        """
        super().__init__()

        self.dim_emb = dim_emb

        self.conv = nn.Conv2d(in_channels, dim_emb, patch_size, stride=patch_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Converts an image batch into a sequence of patch embeddings.

        Args:
            - inputs: input image batch
                      (Tensor, shape: [B, C, H, W])
                      B: batch size
                      C: number of input channels
                      H: image height
                      W: image width

        Returns:
            - patches: sequence of patch embeddings
                       (Tensor, shape: [B, N, D_emb])
                       N: number of image patches
                       D_emb: embedding dimension

        Notes:
            - The convolution produces a feature map of shape
              [B, D_emb, H/P, W/P], where P is patch_size.
            - flatten(2) combines the spatial dimensions.
            - transpose(1, 2) changes the layout to [B, N, D_emb].
        """
        B = inputs.size(0)

        patches = self.conv(inputs)

        patches = patches.flatten(2).transpose(1, 2)

        return patches


class ViTBackbone(nn.Module):
    """
    Vision Transformer backbone for extracting image representations.

    Divides images into patches, adds a learnable CLS token and positional
    embeddings, and processes the resulting sequence using a Transformer
    encoder. Returns the processed CLS token representation.

    Attributes:
        - patch_embed: module that converts images into patch embeddings
        - dropout: dropout applied after adding positional embeddings
        - pos_embed: learnable positional embeddings
                      (Parameter, shape: [1, N+1, D_emb])
        - x_cls: learnable CLS token
                 (Parameter, shape: [1, 1, D_emb])
        - encoder: Transformer encoder
    """

    def __init__(
        self,
        input_size: int,
        patch_size: int,
        num_layers: int,
        num_heads: int,
        dim_emb: int,
        in_channels: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        max_drop_path: float = 0.0
    ) -> None:
        """
        Initializes the Vision Transformer backbone.

        Args:
            - input_size: height and width of the square input image
            - patch_size: height and width of each square image patch
            - num_layers: number of Transformer encoder layers
            - num_heads: number of attention heads per encoder layer
            - dim_emb: embedding dimension
            - in_channels: number of input image channels
            - mlp_ratio: ratio between the MLP hidden dimension and dim_emb
            - qkv_bias: whether to include bias in query, key, and value
              projections
            - attn_dropout: dropout probability applied to attention weights
            - proj_dropout: dropout probability applied to projections
            - max_drop_path: maximum stochastic depth probability

        Notes:
            - input_size must be divisible by patch_size.
            - Number of patches is (input_size / patch_size)².
            - Positional embeddings and the CLS token are initialized using
              truncated normal initialization with standard deviation 0.02.
            - The Transformer encoder uses non-causal attention.
        """
        super().__init__()

        self.patch_embed = PatchEmbed(in_channels, patch_size, dim_emb)

        num_patches = (input_size // patch_size) ** 2
        assert input_size % patch_size == 0, (
            f"input_size ({input_size}) must be divisible by patch_size ({patch_size})")

        self.dropout = nn.Dropout(proj_dropout)

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim_emb))
        self.x_cls = nn.Parameter(torch.zeros(1, 1, dim_emb))

        torch.nn.init.trunc_normal_(self.pos_embed, mean=0, std=0.02)
        torch.nn.init.trunc_normal_(self.x_cls, mean=0, std=0.02)

        self.encoder = Encoder(
            num_layers, dim_emb, num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            proj_dropout=proj_dropout,
            is_causal=False,
            max_drop_path=max_drop_path
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts image features using the Vision Transformer.

        Args:
            - x: input image batch
                 (Tensor, shape: [B, C, H, W])

        Returns:
            - features: CLS token representation after Transformer encoding
                        (Tensor, shape: [B, D_emb])

        Notes:
            - Patch embeddings have shape [B, N, D_emb].
            - The CLS token is expanded across the batch and prepended
              to the patch sequence.
            - Positional embeddings are added before Transformer encoding.
            - The final CLS token representation is selected from position 0.
        """
        B = x.size(0)

        x = self.patch_embed(x)

        x = torch.concat([self.x_cls.expand([B, -1, -1]), x], dim=1)

        x = self.dropout(x + self.pos_embed)

        x = self.encoder(x)

        return x[:, 0]


class HFBackbone(nn.Module):
    """
    Wrapper around a pretrained Hugging Face Vision Transformer.

    Extracts the final CLS token representation from the pretrained model.
    Matches the output format of ViTBackbone.

    Attributes:
        - model: pretrained Hugging Face vision model
    """

    def __init__(self, hf_model: nn.Module) -> None:
        """
        Initializes the pretrained vision backbone wrapper.

        Args:
            - hf_model: pretrained Hugging Face vision model
        """
        super().__init__()
        self.model = hf_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts the CLS token representation from an image batch.

        Args:
            - x: input image batch
                 (Tensor, shape: [B, C, H, W])

        Returns:
            - features: final CLS token representation
                        (Tensor, shape: [B, D_emb])

        Notes:
            - last_block_output contains the final hidden states
              (Tensor, shape: [B, N_tokens, D_emb]).
            - The model receives images through the pixel_values.
            - The CLS representation is selected from token position 0.
        """
        last_block_output = self.model(pixel_values=x).last_hidden_state  # (B, num_tokens, dim_emb)
        return last_block_output[:, 0, :]


class VisionTower(nn.Module):
    """
    Vision encoder that maps images into the shared image-text embedding space.

    Uses a Vision Transformer backbone to extract image features and a
    linear projection layer to map them into the shared projection dimension.
    It can optionally replace the backbone with a pretrained Hugging Face
    vision model.

    Attributes:
        - backbone: image feature extraction module
        - vision_projection: linear projection from dim_emb to dim_proj
        - locked: indicates whether the backbone is frozen, i.e. its
          parameters are not updated during training
    """

    def __init__(
        self,
        input_size: int,
        patch_size: int,
        num_layers: int,
        num_heads: int,
        dim_emb: int,
        dim_proj: int,
        in_channels: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        max_drop_path: float = 0.0
    ) -> None:
        """
        Initializes the vision encoder and projection layer.

        Args:
            - input_size: height and width of the square input image
            - patch_size: height and width of each square image patch
            - num_layers: number of Transformer encoder layers
            - num_heads: number of attention heads per encoder layer
            - dim_emb: backbone embedding dimension
            - dim_proj: output projection dimension
            - in_channels: number of input image channels
            - mlp_ratio: ratio between the MLP hidden dimension and dim_emb
            - qkv_bias: whether to include bias in query, key, and value
              projections
            - proj_dropout: dropout probability applied to projections
            - attn_dropout: dropout probability applied to attention weights
            - max_drop_path: maximum DropPath probability
        """
        super().__init__()

        self.backbone = ViTBackbone(
            input_size, patch_size, num_layers, num_heads, dim_emb,
            in_channels, mlp_ratio, qkv_bias, attn_dropout,
            proj_dropout, max_drop_path
        )
        self.vision_projection = nn.Linear(dim_emb, dim_proj, bias=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encodes images into projected visual embeddings.

        Args:
            - images: input image batch
                      (Tensor, shape: [B, C, H, W])

        Returns:
            - image_features: projected image embeddings
                              (Tensor, shape: [B, D_proj])
                              D_proj: shared embedding dimension

        Notes:
            - The backbone first extracts CLS token features
              (Tensor, shape: [B, D_emb]).
            - The projection layer projects these features to dim_proj.
        """
        x = self.backbone(images)

        return self.vision_projection(x)

    def attach_pretrained(self, hf_model: nn.Module, lock: bool = True) -> None:
        """
        Replaces the current backbone with a pretrained Hugging Face model.

        Args:
            - hf_model: pretrained Hugging Face model
            - lock: whether to freeze the backbone parameters
        """
        self.locked = lock
        self.backbone = HFBackbone(getattr(hf_model, "vit", hf_model))

        if lock:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        """
        Sets the training mode of the vision tower.

        Args:
            - mode: whether to enable training mode

        Returns:
            - self: vision tower instance

        Notes:
            - If the pretrained backbone is locked, it remains in evaluation
              mode even when the rest of the vision tower enters training mode.
        """
        super().train(mode)
        if getattr(self, "locked", False):
            self.backbone.eval()

        return self