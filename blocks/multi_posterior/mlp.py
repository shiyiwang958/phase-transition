"""Three-layer MLP for basin-attraction classification."""

from __future__ import annotations

import torch
from torch import nn


class MLP_large(nn.Module):
    """Map concatenated point/vector features to vertex logits."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        num_hidden_layers: int = 5,
    ) -> None:
        super().__init__()
        layers = []

        if num_hidden_layers == 0:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            # first hidden layer
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))

            # additional hidden layers
            for _ in range(num_hidden_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

            # output layer
            layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)
