from dataclasses import dataclass

import torch
from torch import nn

from .components import (
    GabEncoderBlock,
    GabTemplates,
    PolicyHead,
    ValueHead,
)

N_INPUT_FEATURES = 20

# V1 MODEL

# INPUT: (64, 20)
# per token:
#  - dims 0 - 11 zero/one-hot piece value
#  - dim 12 en passant target marker
#  - dim 13 side to move
#  - dims 14 - 17 castling rights
#  - dim 18 repetition scalar
#  - dim 19 fifty_move_clock scalar
# Token positions are flipped so that the side-to-move is always at the bottom.
# Dims 13-19 are identical on all 64 tokens
# linear projection (64, 20) -> (64, d_model), shared across tokens.

# TRUNK: n_blocks * gab encoder blocks

# OUTPUT: policy head + wdl head

# LOSS WEIGHTS:
# policy 1.0, WDL 0.1, eval 0.1


@dataclass(frozen=True)
class GabEncoderBlockConfig:
    """Configuration for a GAB encoder block."""

    d_model: int
    n_heads: int
    d_head: int
    d_ff: int
    d_1: int | None
    d_2: int
    d_3: int

    def init_templates(self) -> GabTemplates:
        return GabTemplates(self.d_3)

    def init(self) -> GabEncoderBlock:
        return GabEncoderBlock(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_head=self.d_head,
            d_ff=self.d_ff,
            d_1=self.d_1,
            d_2=self.d_2,
            d_3=self.d_3,
        )


@dataclass(frozen=True)
class PolicyHeadConfig:
    """Configuration for the policy head."""

    d_model: int

    def init(self) -> PolicyHead:
        return PolicyHead(self.d_model)


@dataclass(frozen=True)
class ValueHeadConfig:
    """Configuration for the value head."""

    d_model: int
    d_hidden: int

    def init(self) -> ValueHead:
        return ValueHead(self.d_model, self.d_hidden)


@dataclass(frozen=True)
class V1Config:
    """Configuration for the V1 model."""

    d_model: int
    n_blocks: int
    block: GabEncoderBlockConfig
    policy: PolicyHeadConfig
    value: ValueHeadConfig

    def init(self) -> "V1Model":
        assert self.d_model == self.block.d_model
        assert self.d_model == self.policy.d_model
        assert self.d_model == self.value.d_model

        return V1Model(self)


V1_2M_CONFIG = V1Config(
    d_model=192,
    n_blocks=8,
    block=GabEncoderBlockConfig(
        d_model=192,
        n_heads=6,
        d_head=32,
        d_ff=192,
        d_1=8,
        d_2=32,
        d_3=32,
    ),
    policy=PolicyHeadConfig(d_model=192),
    value=ValueHeadConfig(d_model=192, d_hidden=128),
)
""" Based on Chessformer 2.5M ablation, total 2,221,955 parameters """


V1_5M_CONFIG = V1Config(
    d_model=256,
    n_blocks=8,
    block=GabEncoderBlockConfig(
        d_model=256,
        n_heads=8,
        d_head=32,
        d_ff=512,
        d_1=None,
        d_2=64,
        d_3=64,
    ),
    policy=PolicyHeadConfig(d_model=256),
    value=ValueHeadConfig(d_model=256, d_hidden=128),
)
""" Based on Chessformer MAIA-5M, total 5,061,379 parameters """

V1_20M_CONFIG = V1Config(
    d_model=512,
    n_blocks=10,
    block=GabEncoderBlockConfig(
        d_model=512,
        n_heads=16,
        d_head=32,
        d_ff=768,
        d_1=16,
        d_2=64,
        d_3=64,
    ),
    policy=PolicyHeadConfig(d_model=512),
    value=ValueHeadConfig(d_model=512, d_hidden=128),
)
""" Medium-sized model, total 20,699,683 parameters """


class V1Model(nn.Module):
    """V1 model consisting of input projection, GAB encoder blocks, and policy/value heads."""

    def __init__(self, config: V1Config):
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(N_INPUT_FEATURES, config.d_model)
        self.gab_templates = config.block.init_templates()
        self.blocks = nn.ModuleList(config.block.init() for _ in range(config.n_blocks))
        self.policy = config.policy.init()
        self.value = config.value.init()

    def forward(self, input: torch.Tensor) -> "V1Output":
        """Runs a forward pass over a batch of encoded boards.

        Shape: `input` `[B, 64, 20]` -> `V1Output`.
        """
        # [B, 64, 20] -> [B, 64, D] shared-token linear projection.
        x = self.input_proj(input)

        # Trunk; each block generates its own GAB templates and projects them
        # through the shared bias projection.
        for block in self.blocks:
            x = block(x, self.gab_templates)

        # Heads.
        policy_logits = self.policy(x)
        wdl_logits = self.value(x)

        return V1Output(policy_logits=policy_logits, wdl_logits=wdl_logits)


@dataclass(frozen=True)
class V1Output:
    """Per-head logits produced by one forward pass of `V1Model`."""

    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor

    def __repr__(self) -> str:
        # Shape-only, so logging a forward pass never dumps a [B, 4352] tensor.
        return (
            f"V1Output(policy_logits={tuple(self.policy_logits.shape)}, "
            f"wdl_logits={tuple(self.wdl_logits.shape)})"
        )
