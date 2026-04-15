"""Training entry point for the ML task.

This script runs the training loop using PyTorch Lightning.
It imports the DataModule and LightningModule from the task folder.

The AutoML agent does NOT modify this file directly — it only modifies
`lightning_module.py`. The orchestrator runs this script via subprocess.

Contract:
- Writes `metrics.json` at the end with test metrics
- The orchestrator reads `metrics.json` for the structured record
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch

# Import from the task folder — adjust if file names differ
from datamodule import TaskDataModule
from lightning_module import TaskLightningModule


def main(
    data_path: str = "data",
    batch_size: int = 32,
    max_epochs: int = 10,
    metrics_output: str = "metrics.json",
    sanity_only: bool = False,
) -> None:
    """Run the training pipeline.

    Args:
        data_path: Path to the data directory.
        batch_size: Batch size for all dataloaders.
        max_epochs: Maximum number of training epochs.
        metrics_output: Path to write the metrics JSON file.
        sanity_only: If True, run only the sanity check (no training).
    """
    # -----------------------------------------------------------------------
    # DataModule — black box (agent must NOT modify datamodule.py)
    # -----------------------------------------------------------------------
    dm = TaskDataModule(
        data_path=data_path,
        batch_size=batch_size,
        num_workers=0,
    )
    dm.setup("fit")
    dm.setup("test")

    # -----------------------------------------------------------------------
    # LightningModule — this is what the agent modifies
    # -----------------------------------------------------------------------
    model = TaskLightningModule(
        learning_rate=1e-3,
        weight_decay=0.0,
    )

    # -----------------------------------------------------------------------
    # Trainer — configuration that the agent does NOT control
    # -----------------------------------------------------------------------
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        enable_progress_bar=True,
        enable_model_summary=True,
        log_every_n_steps=10,
    )

    if sanity_only:
        # Quick sanity check — catches import errors, shape mismatches
        print("Running sanity check...")
        trainer.validate(model, datamodule=dm)
        print("Sanity check passed!")
        return

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    trainer.fit(model, datamodule=dm)

    # -----------------------------------------------------------------------
    # Test evaluation — this is where the orchestrator gets the primary metric
    # -----------------------------------------------------------------------
    results = trainer.test(model, datamodule=dm)

    # Aggregate test metrics into a single dict
    # results is a list of dicts (one per test dataloader)
    metrics = {}
    for r in results:
        for key, value in r.items():
            if isinstance(value, (int, float)):
                metrics[key] = float(value)

    # Ensure there's a "primary" key — the orchestrator uses this
    if "primary" not in metrics:
        # Default: pick the first metric, or accuracy if present
        metrics["primary"] = metrics.get("test_acc", metrics.get("accuracy", list(metrics.values())[0] if metrics else 0.0))

    # Write metrics JSON for the orchestrator to read
    output = {
        "metrics": metrics,
        "status": "completed",
        "error": None,
    }
    Path(metrics_output).write_text(json.dumps(output, indent=2))
    print(f"Metrics written to {metrics_output}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
