"""LightningModule for the simple classification task.

This is the AUTOML AGENT's playground.
Modify this file to improve the model. Keep the interface stable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl


class SimpleMLP(pl.LightningModule):
    """Basic MLP for binary classification.

    The AutoML agent modifies this file to try different architectures,
    optimizers, loss functions, and training strategies.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        weight_decay: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        # Simple 1-layer network — intentionally basic
        self.network = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits.squeeze(), y.float())
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits.squeeze(), y.float())
        acc = ((logits.squeeze() > 0).long() == y).float().mean()
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits.squeeze(), y.float())
        acc = ((logits.squeeze() > 0).long() == y).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return {"loss": loss.item(), "acc": acc.item()}

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
