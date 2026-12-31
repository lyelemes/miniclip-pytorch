import torch
import torch.nn as nn
from .layers import Encoder


class TextTower(nn.Module):
    """
    Text encoder that converts token sequences into projected text embeddings.

    Combines token embeddings and positional embeddings, processes the
    sequence with a causal Transformer encoder, extracts the EOS
    token representation, and projects it into the shared embedding space.

    Attributes:
        - context_length: maximum supported input sequence length
        - token_embedding: embedding layer mapping token IDs to vectors
        - pos_embed: learnable positional embeddings
                      (Parameter, shape: [L, D])
        - text_encoder: causal Transformer encoder
        - text_projection: linear projection into the shared embedding space
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        num_heads: int,
        dim_emb: int,
        dim_proj: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        max_drop_path: float = 0.0
    ) -> None:
        """
        Initializes the text encoder.

        Args:
            - vocab_size: number of tokens in the vocabulary
            - context_length: maximum number of tokens per sequence
            - num_layers: number of Transformer encoder layers
            - num_heads: number of attention heads per layer
            - dim_emb: token and Transformer embedding dimension
            - dim_proj: output projection dimension
            - mlp_ratio: ratio between the MLP hidden dimension and dim_emb
            - qkv_bias: whether to include bias in query, key, and value
              projections
            - attn_dropout: dropout probability applied to attention weights
            - proj_dropout: dropout probability applied to projection layers
            - max_drop_path: maximum stochastic depth probability

        Notes:
            - Positional embeddings are initialized using truncated normal
              initialization with standard deviation 0.02.
            - The Transformer encoder uses causal attention.
        """
        super().__init__()

        self.context_length = context_length

        self.token_embedding = nn.Embedding(vocab_size, dim_emb)  # (B, context_length, dim_emb)

        self.pos_embed = nn.Parameter(torch.zeros(context_length, dim_emb))

        self.text_encoder = Encoder(
            num_layers, dim_emb, num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            proj_dropout=proj_dropout,
            is_causal=True,
            max_drop_path=max_drop_path
        )  # (B, N, dim_emb)

        self.text_projection = nn.Linear(dim_emb, dim_proj, bias=False)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Encodes token sequences into projected text embeddings.

        Args:
            - token_ids: batch of token IDs
                         (Tensor, shape: [B, L])
                         B: batch size
                         L: sequence length, must not exceed context_length

        Returns:
            - text_features: projected text embeddings
                             (Tensor, shape: [B, D_proj])
                             D_proj: shared embedding dimension

        Notes:
            - eos_idx: position of the end-of-text token for each sequence
                       (Tensor, shape: [B])
            - x: token embeddings combined with positional embeddings
                 (Tensor, shape: [B, L, D_emb])
            - The causal Transformer encoder processes the embedded sequence.
            - The token embeddings at EOS position 
              are projected into the shared embedding space.
        """
        assert token_ids.size(1) <= self.context_length

        eos_idx = token_ids.argmax(dim=-1)

        x = self.token_embedding(token_ids) + self.pos_embed[:token_ids.size(1)]

        x = self.text_encoder(x)

        x = x[torch.arange(token_ids.size(0), device=token_ids.device), eos_idx]  # (B, dim_emb)

        return self.text_projection(x)