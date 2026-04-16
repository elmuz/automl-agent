"""DataModule for the simple classification task.

Generates synthetic 2D classification data at runtime.
This file is a BLACK BOX — the AutoML agent must NOT modify it.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl


class XOR2DDataset(Dataset):
    """Synthetic 2D dataset with XOR-like decision boundary + noise."""

    def __init__(self, n_samples: int = 1000, noise: float = 0.1, seed: int = 42) -> None:
        """Generate samples.

        Args:
            n_samples: Number of samples to generate.
            noise: Standard deviation of feature noise.
            seed: Random seed for reproducibility.
        """
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        
        # Generate features uniformly in [-1, 1]
        self.x = torch.empty(n_samples, 2).uniform_(-1, 1, generator=gen)
        
        # Labels: XOR pattern
        # (x1 > 0 and x2 > 0) or (x1 < 0 and x2 < 0) → 1
        # else → 0
        same_sign = (self.x[:, 0] > 0) == (self.x[:, 1] > 0)
        self.y = same_sign.long()
        
        # Add feature noise
        if noise > 0:
            self.x += torch.randn_like(self.x) * noise
        
        # Flip 10% of labels for noise
        label_noise_mask = torch.rand(n_samples, generator=gen) < 0.1
        self.y[label_noise_mask] = 1 - self.y[label_noise_mask]
        
        self.n_samples = n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class XOR2DDataModule(pl.LightningDataModule):
    """Lightning DataModule for the XOR 2D classification task.

    FORBIDDEN: The AutoML agent must NOT modify this file.
    """

    def __init__(
        self,
        batch_size: int = 64,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train_dataset = XOR2DDataset(n_samples=2000, seed=42)
            self.val_dataset = XOR2DDataset(n_samples=500, seed=123)
        if stage == "test" or stage is None:
            self.test_dataset = XOR2DDataset(n_samples=500, seed=456)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
