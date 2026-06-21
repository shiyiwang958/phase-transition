"""Blocks for the multi-posterior basin classifier."""

from blocks.multi_posterior.mlp import MLP_large
from blocks.multi_posterior.transformer import Transformer_large

__all__ = ["MLP_large", "Transformer_large"]
