"""LightningModule for the ML task.

This is the AUTOML AGENT's playground. The agent will modify this file
to experiment with different model architectures, optimizers, loss functions,
and training strategies.

The DataModule (datamodule.py) is a black box — do NOT modify it.
"""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F


class TaskLightningModule(pl.LightningModule):
    """PyTorch Lightning Module for the ML task.

    The AutoML agent modifies this file to try different strategies.
    Keep the interface stable (method names, signatures) so the training
    script (train.py) always works.
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Initialize the module.

        The AutoML agent may add or modify hyperparameters here.
        Always call `self.save_hyperparameters()` so they are tracked.

        Args:
            learning_rate: Initial learning rate for the optimizer.
            weight_decay: Weight decay (L2 regularization) for the optimizer.
            **kwargs: Additional hyperparameters the agent may add.
        """
        super().__init__()
        self.save_hyperparameters()

        # TODO: Define your model architecture here.
        # The agent will modify this to try different architectures.
        # Example: self.network = nn.Sequential(...)
        self.example_input_array: torch.Tensor | None = None  # For tracing/logging

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        The agent may modify this to change how data flows through the network.

        Args:
            x: Input tensor from the DataModule.

        Returns:
            Output tensor (logits, predictions, etc.).
        """
        # TODO: Implement the forward pass
        # return self.network(x)
        raise NotImplementedError("Implement the forward pass")

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Compute and return the training loss.

        The agent may modify this to change the loss function, add
        regularization, or log additional metrics.

        Args:
            batch: A batch of data from the train_dataloader.
            batch_idx: Index of the batch.

        Returns:
            The loss tensor (must be scalar).
        """
        x, y = batch
        logits = self(x)

        # TODO: Compute the loss.
        # For classification: loss = F.cross_entropy(logits, y)
        # For regression: loss = F.mse_loss(logits, y)
        loss = torch.tensor(0.0, device=self.device)  # placeholder

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Compute and return the validation loss.

        The agent may add metrics logging (accuracy, F1, etc.) here.

        Args:
            batch: A batch of data from the val_dataloader.
            batch_idx: Index of the batch.

        Returns:
            The validation loss tensor.
        """
        x, y = batch
        logits = self(x)

        # TODO: Compute the validation loss and any metrics
        loss = torch.tensor(0.0, device=self.device)  # placeholder

        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> dict[str, float]:
        """Compute test metrics for final evaluation.

        This is where the orchestrator reads the primary metric.
        The agent should log all relevant metrics here.

        Args:
            batch: A batch of data from the test_dataloader.
            batch_idx: Index of the batch.

        Returns:
            Dict of metric names to values. The orchestrator looks for
            a "primary" key or maps the project's evaluation_metric.
        """
        x, y = batch
        logits = self(x)

        # TODO: Compute test metrics
        # Example for classification:
        # acc = (logits.argmax(dim=1) == y).float().mean()
        # self.log("test_acc", acc)
        # return {"test_acc": acc.item()}

        return {"primary": 0.0}  # placeholder

    def configure_optimizers(self) -> Any:
        """Configure the optimizer and optional learning rate scheduler.

        The agent may change the optimizer type, add LR schedulers,
        or add gradient clipping via the Trainer.

        Returns:
            An optimizer, or a dict with 'optimizer' and optional 'lr_scheduler'.
        """
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        return optimizer
