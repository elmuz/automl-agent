"""Experiment tracker — persists structured history to JSON.

Note: The history JSON lives in the ORCHESTRATOR's working directory
(not inside the task repo), because it's the orchestrator's state,
not part of the ML project code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.automl_agent.models import ExperimentHistory, ExperimentResult


class MetricsReader:
    """Reads metrics JSON from training script output.

    Contract: training script writes at completion:
    {"metrics": {"primary": 0.92, "accuracy": 0.92, "loss": 0.15}, "status": "completed"}
    """

    @staticmethod
    def read(path: str | Path) -> dict[str, float]:
        data = json.loads(Path(path).read_text())
        if "metrics" not in data:
            raise ValueError(f"Missing 'metrics' key in {path}")
        return {k: float(v) for k, v in data["metrics"].items()}


class ExperimentTracker:
    """Append-only tracker persisted to history.json."""

    def __init__(self, log_path: str | Path = "experiments/history.json") -> None:
        self.log_path = Path(log_path)
        self.history = ExperimentHistory()
        self._load()

    def _load(self) -> None:
        if self.log_path.exists():
            self.history = ExperimentHistory.model_validate(
                json.loads(self.log_path.read_text())
            )

    def _save(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(self.history.model_dump_json(indent=2))

    def add(self, result: ExperimentResult) -> None:
        self.history.add(result)
        self._save()

    def update(self, experiment_id: str, **kwargs: Any) -> None:
        exp = self.history.get(experiment_id)
        if exp is None:
            raise ValueError(f"Experiment {experiment_id} not found")
        for key, value in kwargs.items():
            setattr(exp, key, value)
        self._save()
