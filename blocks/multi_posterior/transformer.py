"""Transformer encoder for basin-attraction classification."""

from __future__ import annotations

import torch
from torch import nn


class Transformer_large(nn.Module):
    """Map per-vertex point/vector tokens to vertex logits."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        num_layers: int = 5,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if input_dim % output_dim != 0:
            raise ValueError(
                "Transformer_large expects features grouped by vertex; "
                f"got input_dim={input_dim} and output_dim={output_dim}"
            )
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")

        self.output_dim = output_dim
        self.token_dim = input_dim // output_dim
        self.input_projection = nn.Linear(self.token_dim, hidden_dim)
        self.vertex_embedding = nn.Parameter(torch.zeros(1, output_dim, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
        )
        self.output_projection = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch_size = features.shape[0]
        tokens = features.reshape(batch_size, self.token_dim, self.output_dim).transpose(1, 2)
        hidden = self.input_projection(tokens) + self.vertex_embedding
        encoded = self.encoder(hidden)
        return self.output_projection(encoded).squeeze(-1)
