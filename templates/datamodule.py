"""DataModule for the ML task.

This file defines how data is loaded, split, and preprocessed.
It is FORBIDDEN for the AutoML agent to modify — treat as a black box.

The user should fill in the methods marked with TODO.
See: https://lightning.ai/docs/pytorch/stable/data/datamodule.html
"""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Dataset — implement your dataset logic here
# ---------------------------------------------------------------------------

class TaskDataset(Dataset):
    """A PyTorch Dataset for this task.

    The AutoML agent will NOT see or modify this class.
    It must return (input_tensor, target_tensor) pairs from __getitem__.
    """

    def __init__(self, data_path: str, split: str = "train", **kwargs: Any) -> None:
        """Initialize the dataset.

        Args:
            data_path: Path to the data file(s).
            split: One of "train", "val", "test".
            **kwargs: Additional arguments (e.g., transforms, augmentations).
        """
        self.data_path = data_path
        self.split = split
        # TODO: Load your data here (CSV, images, etc.)
        # Store samples and targets as lists or numpy arrays

    def __len__(self) -> int:
        """Return the number of samples in this split."""
        # TODO: Return the number of samples
        return 0

    def __getitem__(self, idx: int) -> tuple:
        """Return a single sample as (input, target) tensors.

        The input should be a tensor ready for the model (e.g., float32).
        The target should match what the loss function expects.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            Tuple of (input_tensor, target_tensor).
        """
        # TODO: Load and preprocess the sample at index idx
        # Apply any transforms/augmentations for the current split
        # Return (x, y) as torch tensors
        ...


# ---------------------------------------------------------------------------
# DataModule — this is what Lightning's Trainer uses
# ---------------------------------------------------------------------------

class TaskDataModule(pl.LightningDataModule):
    """Lightning DataModule for the ML task.

    The AutoML agent will NOT see or modify this class.
    Fill in the methods below to define how data flows through training.
    """

    def __init__(
        self,
        data_path: str,
        batch_size: int = 32,
        num_workers: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize the DataModule.

        Args:
            data_path: Path to the data directory or file.
            batch_size: Batch size for all dataloaders.
            num_workers: Number of worker processes for data loading.
            **kwargs: Additional arguments passed to TaskDataset.
        """
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.extra_kwargs = kwargs

        # Datasets are populated in setup()
        self.train_dataset: Dataset | None = None
        self.val_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None

    def setup(self, stage: str | None = None) -> None:
        """Called on every process in DDP. Use this to set up datasets.

        Args:
            stage: Either "fit", "validate", "test", or "predict".
        """
        if stage == "fit" or stage is None:
            # TODO: Create train and validation datasets
            # self.train_dataset = TaskDataset(self.data_path, split="train", **self.extra_kwargs)
            # self.val_dataset = TaskDataset(self.data_path, split="val", **self.extra_kwargs)
            pass

        if stage == "test" or stage is None:
            # TODO: Create test dataset
            # self.test_dataset = TaskDataset(self.data_path, split="test", **self.extra_kwargs)
            pass

    def train_dataloader(self) -> DataLoader:
        """Return the training dataloader."""
        if self.train_dataset is None:
            raise RuntimeError("Call setup('fit') before accessing train_dataloader")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation dataloader."""
        if self.val_dataset is None:
            raise RuntimeError("Call setup('fit') before accessing val_dataloader")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Return the test dataloader."""
        if self.test_dataset is None:
            raise RuntimeError("Call setup('test') before accessing test_dataloader")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
