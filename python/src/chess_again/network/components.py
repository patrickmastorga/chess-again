import math

import torch
import torch.nn.functional as F
from torch import nn

BOARD_SIZE = 8
N_SQUARES = BOARD_SIZE * BOARD_SIZE
N_UNDERPROMOTION = 4
PENULTIMATE_RANK_START = 48
LAST_RANK_START = 56
"""Number of promotion policy classes: one per promotion cell and piece."""
N_PROMOTION_POLICY_CLASSES = BOARD_SIZE * BOARD_SIZE * N_UNDERPROMOTION
"""Number of from-to policy classes: one per source/destination pair."""
N_FROM_TO_POLICY_CLASSES = N_SQUARES * N_SQUARES
"""Size of the flattened policy vector the model predicts."""
N_POLICY_CLASSES = N_FROM_TO_POLICY_CLASSES + N_PROMOTION_POLICY_CLASSES
"""Offset of the promotion classes inside the flattened policy vector."""
PROMOTION_OFFSET = N_FROM_TO_POLICY_CLASSES
N_WDL_CLASSES = 3

# ENCODER BLOCK + GAB:
#  - LayerNorm
#  - 3 x linear projection -> (64, d_model) -> (64, n_head * d_head), (64, n_head * d_head), (64, n_head * d_head)
#  - reshape each -> (n_heads, 64, d_head), n_heads x Q, n_heads x K, n_heads x V
#  - scaled dot product n_heads x QK^T/sqrt(d_head) -> (n_heads, 64, 64)
#  - GAB bias:
#     - linear projection + flatten (64, d_model) -> (64, d_1) -> (64 * d_1,) OR mean-pool over tokens (64, d_model) -> (d_model,)
#     - linear projection + GELU + LayerNorm (64 * d_1,) OR (d_model,) -> (d_2,)
#     - linear projection + GELU + LayerNorm + unflatten (d_2,) -> (n_heads * d_3,) -> (n_heads, d_3)
#     - linear projection + reshape -> (n_heads, d_3) -> (n_heads, 4096) -> (n_heads, 64, 64), shared across model
#  - n_heads x softmax(scaled dot product + GAB bias) @ V -> (n_heads, 64, d_head)
#  - reshape -> (64, n_heads * d_head) + linear projection -> (64, d_model)
#  - residual connection
#  - LayerNorm
#  - linear projection + GELU + linear projection
#  - residual connection


class GabTemplates(nn.Module):
    """Shared projection from `(B, H, d_3)` to the full `(B, H, S, S)` bias map."""

    def __init__(self, d_3: int):
        super().__init__()
        self.bias = nn.Linear(d_3, N_SQUARES * N_SQUARES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects per-head vectors into attention bias maps.

        Shape: `x` `[B, H, d_3]` -> `[B, H, S, S]`.
        """
        batch_size, n_heads, _d_templates = x.shape

        bias = self.bias(x)
        return bias.reshape(batch_size, n_heads, N_SQUARES, N_SQUARES)



class GabHead(nn.Module):
    """Computes the per-head GAB bias from the attention input and shared templates."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_1: int | None,
        d_2: int,
        d_3: int,
    ):
        super().__init__()
        self.down_proj = nn.Linear(d_model, d_1) if d_1 is not None else None
        self.hidden = nn.Linear(N_SQUARES * d_1 if d_1 is not None else d_model, d_2)
        self.norm1 = nn.LayerNorm(d_2, eps=1e-5)
        self.up_proj = nn.Linear(d_2, n_heads * d_3)
        self.norm2 = nn.LayerNorm(n_heads * d_3, eps=1e-5)

        self.n_heads = n_heads
        self.d_1 = d_1
        self.d_2 = d_2
        self.d_3 = d_3

    def forward(self, tokens: torch.Tensor, templates: GabTemplates) -> torch.Tensor:
        """Computes the per-head GAB bias from the attention input.

        Shape: `tokens` `[B, S, D]` -> `[B, H, S, S]`.
        """
        batch_size, _seq_len, d_model = tokens.shape
        assert (self.down_proj is not None) == (self.d_1 is not None), (
            f"this GabHead has down_proj = {self.down_proj is not None} "
            f"but d_1 = {self.d_1}"
        )

        if self.down_proj is not None and self.d_1 is not None:
            # Project tokens and flatten.
            projected = self.down_proj(tokens)
            pooled = projected.reshape(batch_size, N_SQUARES * self.d_1)
        else:
            # Mean-pool over tokens: [B, S, D] -> [B, D].
            pooled = tokens.mean(dim=1).reshape(batch_size, d_model)

        hidden = self.hidden(pooled)
        hidden = F.gelu(hidden)
        hidden = self.norm1(hidden)
        hidden = self.up_proj(hidden)
        hidden = F.gelu(hidden)
        hidden = self.norm2(hidden)
        hidden = hidden.reshape(batch_size, self.n_heads, self.d_3)
        return templates(hidden)


class GabEncoderBlock(nn.Module):
    """Transformer encoder block with GAB attention."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_ff: int,
        d_1: int | None,
        d_2: int,
        d_3: int,
    ):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model, eps=1e-5)
        self.gab = GabHead(d_model, n_heads, d_1, d_2, d_3)
        self.q_proj = nn.Linear(d_model, n_heads * d_head)
        self.k_proj = nn.Linear(d_model, n_heads * d_head)
        self.v_proj = nn.Linear(d_model, n_heads * d_head)
        self.out_proj = nn.Linear(n_heads * d_head, d_model)
        self.norm_ff = nn.LayerNorm(d_model, eps=1e-5)
        self.ff_in = nn.Linear(d_model, d_ff)
        self.ff_out = nn.Linear(d_ff, d_model)

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_ff = d_ff

    def gab_attention(self, x: torch.Tensor, templates: GabTemplates) -> torch.Tensor:
        """Computes self-attention with GAB bias.

        Shape: `x` `[B, S, D]` -> `[B, S, D]`.
        """
        batch_size, seq_len, _ = x.shape
        head_shape = (batch_size, seq_len, self.n_heads, self.d_head)

        # GAB templates are compressed from the attention input itself.
        gab_bias = self.gab(x, templates)

        q = self.q_proj(x).reshape(head_shape)
        k = self.k_proj(x).reshape(head_shape)
        v = self.v_proj(x).reshape(head_shape)

        # [B, S, H, Dh] -> [B, H, S, Dh].
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        context = F.scaled_dot_product_attention(q, k, v, attn_mask=gab_bias)

        # [B, H, S, Dh] -> [B, S, H, Dh] -> [B, S, D].
        context = context.transpose(1, 2)
        context = context.reshape(batch_size, seq_len, self.d_model)
        return self.out_proj(context)

    def forward(self, x: torch.Tensor, templates: GabTemplates) -> torch.Tensor:
        """Forward pass through the GAB encoder block.

        Shape: `x` `[B, S, D]` -> `[B, S, D]`.
        """
        h = self.norm_attn(x)
        h = self.gab_attention(h, templates)
        x = x + h

        h = self.norm_ff(x)
        h = self.ff_out(F.gelu(self.ff_in(h)))
        return x + h


# POLICY HEAD:
#  - scaled dot product with d = d_model -> (64, 64) from/to logits
#  - linear projection on last-rank keys -> additive bias, 4 extra logits per penultimate->last-rank traversal
#  - cross entropy loss
#  - Note: moves are always from whites perspective


class PolicyHead(nn.Module):
    """Computes the move logits from the trunk tokens."""
    def __init__(self, d_model: int):
        super().__init__()
        self.sq_from_proj = nn.Linear(d_model, d_model, bias=False)
        self.sq_to_proj = nn.Linear(d_model, d_model, bias=False)
        self.promotion_bias_proj = nn.Linear(d_model, N_UNDERPROMOTION, bias=False)

        self.d_model = d_model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Computes the flattened policy logits.

        Shape: `tokens` `[B, 64, D]` -> `[B, 4352]`.

        The first 4096 entries are `source * 64 + dest` from-to scores; the
        trailing 256 are promotion scores indexed
        `(from_file * 8 + to_file) * 4 + piece` (piece order: knight, bishop,
        rook, queen).
        """
        batch_size, n_squares, _ = tokens.shape
        assert n_squares == N_SQUARES

        # From/to logits: [B, S, D] @ [B, D, S] -> [B, S, S], scaled by 1/sqrt(d).
        sq_from = self.sq_from_proj(tokens)
        sq_to = self.sq_to_proj(tokens)
        from_to = sq_from @ sq_to.transpose(1, 2) * (1.0 / math.sqrt(self.d_model))

        # Last-rank to-square vectors: [B, S, D] -> [B, 8, D].
        last_rank = sq_to.narrow(1, LAST_RANK_START, BOARD_SIZE)
        # Promotion-piece biases: [B, 8, 4].
        promo_biases = self.promotion_bias_proj(last_rank)

        # Base scores of penultimate->last-rank traversals: [B, 8, 8].
        base = from_to.narrow(1, PENULTIMATE_RANK_START, BOARD_SIZE).narrow(
            2, LAST_RANK_START, BOARD_SIZE
        )
        # Add the per-destination-file bias: [B, 8(from), 8(to), 1] + [B, 1, 8(to), 4].
        promotion_logits = base.reshape(
            batch_size, BOARD_SIZE, BOARD_SIZE, 1
        ) + promo_biases.reshape(batch_size, 1, BOARD_SIZE, N_UNDERPROMOTION)

        return torch.cat(
            [
                from_to.reshape(batch_size, N_FROM_TO_POLICY_CLASSES),
                promotion_logits.reshape(batch_size, N_PROMOTION_POLICY_CLASSES),
            ],
            dim=1,
        )


# VALUE HEAD:
#  - mean-pool over tokens (64, d_model) -> (d_model,)
#  - LayerNorm
#  - linear projection + RELU (d_model,) -> (d_hidden,)
#  - WDL logits linear projection (d_hidden,) -> (3,); cross entropy loss on game result


class ValueHead(nn.Module):
    """Computes WDL logits from the trunk tokens."""
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=1e-5)
        self.hidden = nn.Linear(d_model, d_hidden)
        self.wdl = nn.Linear(d_hidden, N_WDL_CLASSES)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Computes WDL logits from the trunk token stream.

        Shape: `tokens` `[B, S, D]` -> `[B, 3]`.
        """
        batch_size, _seq_len, d_model = tokens.shape

        # Mean-pool over tokens: [B, S, D] -> [B, D].
        pooled = tokens.mean(dim=1).reshape(batch_size, d_model)
        pooled = self.norm(pooled)
        hidden = F.relu(self.hidden(pooled))
        return self.wdl(hidden)
