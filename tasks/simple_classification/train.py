"""Training entry point for the simple classification task.

Runs the training loop using PyTorch Lightning.
The AutoML agent does NOT modify this file.

Contract:
- Writes `metrics.json` at the end with test metrics
- The orchestrator reads `metrics.json` for the structured record
"""

from __future__ import annotations

import json
from pathlib import Path

import pytorch_lightning as pl
import torch

from datamodule import XOR2DDataModule
from lightning_module import SimpleMLP


def main(
    batch_size: int = 64,
    max_epochs: int = 50,
    metrics_output: str = "metrics.json",
    sanity_only: bool = False,
) -> None:
    dm = XOR2DDataModule(batch_size=batch_size)
    dm.setup("fit")
    dm.setup("test")

    model = SimpleMLP(
        learning_rate=0.01,
        weight_decay=0.0,
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        enable_progress_bar=True,
        enable_model_summary=True,
        log_every_n_steps=10,
    )

    if sanity_only:
        print("Running sanity check...")
        trainer.validate(model, datamodule=dm)
        print("Sanity check passed!")
        return

    trainer.fit(model, datamodule=dm)
    results = trainer.test(model, datamodule=dm)

    metrics = {}
    for r in results:
        for key, value in r.items():
            if isinstance(value, (int, float)):
                metrics[key] = float(value)

    if "primary" not in metrics:
        metrics["primary"] = metrics.get("test_acc", metrics.get("accuracy", list(metrics.values())[0] if metrics else 0.0))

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
