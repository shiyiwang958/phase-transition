"""Lightning module for basin-attraction classification."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from lightning.pytorch import LightningModule
except ModuleNotFoundError:
    from pytorch_lightning import LightningModule

from blocks.single_posterior import MLP_small
from blocks.multi_posterior import MLP_large, Transformer_large


MODEL_TYPES = {"mlp", "transformer"}


class BasinClassifier(LightningModule):
    """Train a classifier to predict the attracting vertex from initial state features."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-4,
        use_multi_posterior: bool = False,
        model_type: str = "mlp",
    ) -> None:
        super().__init__()
        model_type = model_type.lower()
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {sorted(MODEL_TYPES)}, got {model_type!r}")

        self.save_hyperparameters()
        self.multiposterior = bool(use_multi_posterior)
        self.model_type = model_type
        if model_type == "transformer":
            self.model = Transformer_large(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        elif not self.multiposterior:
            self.model = MLP_small(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        else:
            self.model = MLP_large(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model(features)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self(features), dim=-1)

    def _step(self, batch: tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        features, labels = batch
        logits = self(features)
        loss = F.cross_entropy(logits, labels)
        predictions = torch.argmax(logits, dim=-1)
        accuracy = (predictions == labels).float().mean()

        self.log(f"{stage}_loss", loss, on_step=stage == "train", on_epoch=True, prog_bar=True)
        self.log(f"{stage}_acc", accuracy, on_step=stage == "train", on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "val")

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "test")

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameters(),
            lr=float(self.hparams.lr),
            weight_decay=float(self.hparams.weight_decay),
        )
