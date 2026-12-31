
import torch
import torch.nn as nn


class DropPath(nn.Module):
    """
    DropPath regularization.

    Randomly keeps or drops the residual branch independently
    for each sample in the batch during training.
    """

    def __init__(self, p: float):
        """
        Initializes the DropPath module.

        Args:
            - p: probability of dropping a residual branch (float, 0 <= p < 1)
        """
        super().__init__()
        assert 0 <= p < 1, f"p must be in [0, 1), got {p}"
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies regularization to the input tensor.

        Args:
            - x: input tensor (Tensor, shape: [B, N, dim] or generally [B, ...])
                B: batch size
                N: sequence length
                dim: embedding dimension

        Returns:
            - output: tensor with randomly dropped residual branches
                      (Tensor, same shape as x)

        Notes:
            - During evaluation, the input is returned unchanged.
            - During training, each sample receives a binary mask.
            - Output is scaled by 1 / (1 - p).
        """

        if not self.training or self.p == 0:

            return x
                    
        else:
            B = x.size(0) # x (B, N, dim)
            
            mask = torch.empty(B, device=x.device, dtype=x.dtype)

            mask.bernoulli_(1-self.p)

            return x*mask.reshape((B,)+(1,)*(x.ndim-1))*1/(1-self.p)


class AttentionLayer(nn.Module):
    """
    Multi-head self-attention layer.

    Projects the input into query, key, and value representations,
    applies scaled dot-product attention, and projects the result
    back to the embedding dimension.
    """

    def __init__(
        self,
        num_heads: int,
        dim_emb: int,
        proj_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qkv_bias: bool = True,
        is_causal: bool = False
    ):
        """
        Initializes the multi-head attention layer.

        Args:
            - num_heads: number of attention heads (int)
            - dim_emb: embedding dimension (int)
            - proj_dropout: dropout probability applied after output projection (float)
            - attn_dropout: dropout probability applied to attention weights (float)
            - qkv_bias: whether to use bias in the QKV projection (bool)
            - is_causal: whether to apply causal attention masking (bool)

        Attributes:
            - dim_k: dimension of each attention head (int, dim_emb // num_heads)
            - qkv: linear projection producing queries, keys, and values
            - out_proj: output linear projection
            - attn_dropout: attention dropout probability (float)
            - proj_dropout: output projection dropout (nn.Dropout)
        """
        super().__init__()
        assert dim_emb % num_heads == 0, f"dim_emb ({dim_emb}) must be divisible by num_heads ({num_heads})"
        
        self.num_heads = num_heads
        self.dim_emb = dim_emb
        self.dim_k = dim_emb//num_heads

        self.is_causal = is_causal
        
        self.qkv = nn.Linear(dim_emb, 3*dim_emb, bias=qkv_bias)
        self.out_proj = nn.Linear(dim_emb, dim_emb)
        self.attn_dropout = attn_dropout
        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Computes multi-head self-attention.

        Args:
            - inputs: input embeddings (Tensor, shape: [B, N, dim_emb])
                B: batch size
                N: sequence length
                dim_emb: embedding dimension

        Returns:
            - output: attention output after projection and dropout
                      (Tensor, shape: [B, N, dim_emb])

        Notes:
            - Q, K, V are initially projected to shape [B, N, dim_emb].
            - Each is reshaped into [B, num_heads, N, dim_k].
            - Attention is computed independently for each head.
            - Attention outputs are concatenated before the final projection.
        """

        B, N = inputs.size(0), inputs.size(1)

        QKV = self.qkv(inputs)

        q_h, k_h, v_h = torch.chunk(QKV, 3, -1)

        q_h = q_h.view(B, N, self.num_heads, self.dim_k).permute(0, 2, 1, 3)
        k_h = k_h.view(B, N, self.num_heads, self.dim_k).permute(0, 2, 1, 3)
        v_h = v_h.view(B, N, self.num_heads, self.dim_k).permute(0, 2, 1, 3)

        attn_H = nn.functional.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=self.is_causal,
                                                            dropout_p=self.attn_dropout if self.training else 0.0)

        attn_H = attn_H.permute((0, 2, 1, -1)).contiguous().view(B, N, self.dim_emb)
        
        return self.proj_dropout(self.out_proj(attn_H))


class MLP(nn.Module):
    """
    Feed-forward network used inside a Transformer block.

    Consists of two linear layers with GELU activation
    and dropout applied after the activation and second projection.
    """

    def __init__(self, dim_emb: int, mlp_ratio: float = 4.0, proj_dropout: float = 0.0):
        """
        Initializes the MLP.

        Args:
            - dim_emb: input and output embedding dimension (int)
            - mlp_ratio: expansion factor for the hidden dimension (float)
            - proj_dropout: dropout probability (float)

        Attributes:
            - dim_out: hidden dimension (int, dim_emb * mlp_ratio)
            - linear1: first linear projection (dim_emb -> dim_out)
            - linear2: second linear projection (dim_out -> dim_emb)
            - activation: GELU activation function
            - proj_dropout: dropout layer
        """
        super().__init__()

        dim_out = int(dim_emb * mlp_ratio)
        self.linear1 = nn.Linear(dim_emb, dim_out)
        self.linear2 = nn.Linear(dim_out, dim_emb)
        self.activation = nn.GELU()
        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Applies the feed-forward network to the input.

        Args:
            - inputs: input embeddings (Tensor, shape: [B, N, dim_emb])

        Returns:
            - output: transformed embeddings (Tensor, shape: [B, N, dim_emb])

        Notes:
            - Hidden dimension = int(dim_emb * mlp_ratio).
            - GELU activation is applied between the two linear layers.
        """
        out = self.linear1(inputs)
        out = self.activation(out)
        out = self.proj_dropout(out)
        out = self.linear2(out)
        out = self.proj_dropout(out)

        return out


class AttentionBlock(nn.Module):
    """
    Transformer block combining multi-head self-attention and an MLP.

    Uses pre-normalization, residual connections, and DropPath regularization.
    """

    def __init__(
        self,
        num_heads: int,
        dim_emb: int,
        mlp_ratio: float = 4.0,
        proj_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        qkv_bias: bool = True,
        is_causal: bool = False,
        drop_path: float = 0.0
    ):
        """
        Initializes the Transformer attention block.

        Args:
            - num_heads: number of attention heads (int)
            - dim_emb: embedding dimension (int)
            - mlp_ratio: MLP hidden dimension expansion factor (float)
            - proj_dropout: dropout probability for projections and MLP (float)
            - attn_dropout: attention dropout probability (float)
            - qkv_bias: whether QKV projections use bias (bool)
            - is_causal: whether causal attention masking is enabled (bool)
            - drop_path: probability of dropping the residual branch for each sample (float, 0 <= drop_path < 1)

        Attributes:
            - attn: multi-head self-attention layer (AttentionLayer)
            - pre_attn: LayerNorm before attention (nn.LayerNorm)
            - pre_mlp: LayerNorm before MLP (nn.LayerNorm)
            - mlp: feed-forward network (MLP)
            - drop_path: DropPath module (DropPath)
        """
        super().__init__()

        self.attn = AttentionLayer(num_heads, dim_emb, proj_dropout, attn_dropout, qkv_bias, is_causal)
        self.pre_attn = nn.LayerNorm(dim_emb)
        self.pre_mlp = nn.LayerNorm(dim_emb)
        self.mlp = MLP(dim_emb, mlp_ratio, proj_dropout)

        self.drop_path = DropPath(drop_path)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Applies attention and MLP transformations with residual connections.

        Args:
            - inputs: input embeddings (Tensor, shape: [B, N, dim_emb])

        Returns:
            - output: transformed embeddings (Tensor, shape: [B, N, dim_emb])

        Notes:
            - First residual branch: inputs + DropPath(Attention(LayerNorm(inputs))).
            - Second residual branch: x + DropPath(MLP(LayerNorm(x))).
        """
        x = self.pre_attn(inputs)
        x = inputs + self.drop_path(self.attn(x))

        h = self.pre_mlp(x)
        h = self.mlp(h)

        return x + self.drop_path(h)


class Encoder(nn.Module):
    """
    Transformer encoder consisting of multiple AttentionBlocks.

    Applies a series of Transformer blocks and a LayerNorm.
    """

    def __init__(
        self,
        num_layers: int,
        dim_emb: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        is_causal: bool = False,
        max_drop_path: float = 0.0
    ):
        """
        Initializes the Transformer encoder.

        Args:
            - num_layers: number of Transformer blocks (int)
            - dim_emb: embedding dimension (int)
            - num_heads: number of attention heads per block (int)
            - mlp_ratio: MLP hidden dimension expansion factor (float)
            - qkv_bias: whether QKV projections use bias (bool)
            - attn_dropout: attention dropout probability (float)
            - proj_dropout: projection and MLP dropout probability (float)
            - is_causal: whether causal attention masking is enabled (bool)
            - max_drop_path: maximum probability in DropPath modules (float)

        Attributes:
            - blocks: sequence of AttentionBlocks (nn.ModuleList)
            - norm: final LayerNorm (nn.LayerNorm)

        Notes:
            - DropPath probabilities increase linearly from 0 to max_drop_path.
            - Each block receives its own DropPath probability.
        """
        super().__init__()

        assert num_layers > 0
        assert 0 <= max_drop_path < 1

        drop_path_rates = torch.linspace(0, max_drop_path, num_layers).tolist()
        self.blocks = nn.ModuleList([AttentionBlock(num_heads, dim_emb, mlp_ratio, proj_dropout, attn_dropout, qkv_bias, is_causal, drop_path_rates[i]) for i in range(num_layers)])
        self.norm = nn.LayerNorm(dim_emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encodes the input sequence using multiple Transformer blocks.

        Args:
            - x: input embeddings (Tensor, shape: [B, N, dim_emb])
                B: batch size
                N: sequence length
                dim_emb: embedding dimension

        Returns:
            - output: encoded and normalized embeddings
                      (Tensor, shape: [B, N, dim_emb])

        Notes:
            - The input is passed sequentially through all AttentionBlocks.
            - A final LayerNorm is applied after the last block.
        """
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)

        return x
