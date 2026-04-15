"""Core data models for the AutoML agent system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Project Description — context for the LLM
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    OBJECT_DETECTION = "object_detection"
    SEGMENTATION = "segmentation"
    NLP_CLASSIFICATION = "nlp_classification"
    OTHER = "other"


class ProjectDescription(BaseModel):
    """Describes the ML problem and constraints. Always prepended to the LLM prompt."""

    name: str
    task_type: TaskType
    description: str = ""
    dataset_path: str = ""
    target_column: str = ""
    evaluation_metric: str = "accuracy"  # primary metric to optimize
    evaluation_direction: str = "maximize"  # "maximize" or "minimize"
    constraints: list[str] = Field(default_factory=list)  # e.g. ["max 1 GPU", "train time < 2h"]
    baseline_score: float | None = None
    target_score: float | None = None

    def summary(self) -> str:
        return (
            f"Task: {self.task_type.value} | "
            f"Metric: {self.evaluation_metric} ({self.evaluation_direction}) | "
            f"Target: {self.target_score or 'none'} | "
            f"Constraints: {', '.join(self.constraints) or 'none'}"
        )


# ---------------------------------------------------------------------------
# Experiment Definition
# ---------------------------------------------------------------------------

class ExperimentDefinition(BaseModel):
    """Defines a single experiment. The data-scientist-agent operates within this perimeter."""

    experiment_id: str = Field(default_factory=lambda: uuid4().hex[:8])
    description: str = ""
    strategy_notes: str = ""

    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    framework: str = "pytorch-lightning"
    entry_point: str = "train.py"

    allowed_files: list[str] = Field(
        default_factory=lambda: ["**/lightning_module.py", "**/model.py", "**/module.py"],
    )
    forbidden_files: list[str] = Field(
        default_factory=lambda: ["**/datamodule.py", "**/data.py", "**/dataset.py",
                                  "requirements.txt", "pyproject.toml", "setup.py"],
    )


# ---------------------------------------------------------------------------
# Experiment Result — the core record: {strategy, hparams, commit, metrics}
# ---------------------------------------------------------------------------

class ExperimentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SANITY_FAILED = "sanity_failed"
    STOPPED = "stopped"


class ExperimentResult(BaseModel):
    """Single experiment result. This is the structured record persisted to history.json."""

    experiment_id: str
    status: ExperimentStatus = ExperimentStatus.PENDING
    strategy: str = ""  # what was attempted (textual)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    commit_hash: str | None = None  # git commit/tag in the task repo
    metrics: dict[str, float] = Field(default_factory=dict)
    error_trace: str | None = None  # stack trace for failed experiments
    error_message: str | None = None  # short error description
    started_at: datetime | None = None
    completed_at: datetime | None = None

    def primary_metric(self) -> float | None:
        return self.metrics.get("primary")

    def short_summary(self) -> str:
        metric_str = f" | primary={self.primary_metric()}" if self.primary_metric() is not None else ""
        return f"[{self.experiment_id}] {self.status.value}{metric_str}"


# ---------------------------------------------------------------------------
# Experiment History — the structured JSON that feeds back into LLM prompts
# ---------------------------------------------------------------------------

class ExperimentHistory(BaseModel):
    """Append-only log. This IS the structured data serialized into LLM prompts."""

    experiments: list[ExperimentResult] = Field(default_factory=list)

    def add(self, result: ExperimentResult) -> None:
        self.experiments.append(result)

    def get(self, experiment_id: str) -> ExperimentResult | None:
        for exp in self.experiments:
            if exp.experiment_id == experiment_id:
                return exp
        return None

    def best(self, direction: str = "maximize") -> ExperimentResult | None:
        completed = [e for e in self.experiments
                     if e.status == ExperimentStatus.COMPLETED and e.primary_metric() is not None]
        if not completed:
            return None
        key = lambda e: e.primary_metric() or 0
        return max(completed, key=key) if direction == "maximize" else min(completed, key=key)

    def recent(self, n: int = 5) -> list[ExperimentResult]:
        return self.experiments[-n:]

    def completed(self) -> list[ExperimentResult]:
        return [e for e in self.experiments if e.status == ExperimentStatus.COMPLETED]

    def failed(self) -> list[ExperimentResult]:
        return [e for e in self.experiments
                if e.status in (ExperimentStatus.FAILED, ExperimentStatus.SANITY_FAILED)]

    # ---- Prompt rendering ----

    def to_prompt(self, direction: str = "maximize", recent_n: int = 5) -> str:
        """Render the full history for LLM prompt consumption.

        Structure (always re-iterated):
        1. Problem recap
        2. Summary of ALL routes (what worked, what failed, what to avoid)
        3. Recent experiments (detailed — for trend analysis)
        4. Hyperparameter trend tables (numerical patterns)
        """
        parts = [self._summary_block()]
        parts.append(self._recent_block(recent_n))
        parts.append(self._hparam_trend_block())
        return "\n".join(parts)

    def _summary_block(self) -> str:
        """Compressed summary of all experiments — avoids dead-end routes."""
        if not self.experiments:
            return "## Experiment History\n\nNo experiments have been run yet."

        lines = ["## Experiment History\n"]
        completed = self.completed()
        failed = self.failed()

        if completed:
            best = self.best()
            lines.append(f"### Completed experiments: {len(completed)}")
            lines.append(f"  Best so far: {best.experiment_id} (primary={best.primary_metric()})\n")

            # Group by strategy for pattern detection
            strategy_scores: dict[str, list[float]] = {}
            for exp in completed:
                s = exp.strategy or "unnamed"
                if exp.primary_metric() is not None:
                    strategy_scores.setdefault(s, []).append(exp.primary_metric())

            for strategy, scores in strategy_scores.items():
                avg = sum(scores) / len(scores)
                lines.append(f"  '{strategy}' → avg primary={avg:.4f} ({len(scores)} runs)")

        if failed:
            lines.append(f"\n### Failed experiments: {len(failed)}")
            for exp in failed:
                err = (exp.error_trace or exp.error_message or "unknown")[:150]
                lines.append(f"  {exp.experiment_id}: {err}")

        return "\n".join(lines)

    def _recent_block(self, n: int) -> str:
        """Detailed view of recent experiments for trend analysis."""
        recent = self.recent(n)
        if not recent:
            return ""

        lines = ["\n## Recent Experiments (Detailed)\n"]
        for exp in recent:
            lines.append(f"### Experiment {exp.experiment_id} ({exp.status.value})")
            lines.append(f"  Strategy: {exp.strategy}")
            if exp.hyperparameters:
                lines.append(f"  Hyperparameters: {exp.hyperparameters}")
            if exp.metrics:
                lines.append(f"  Metrics: {exp.metrics}")
            if exp.error_trace:
                lines.append(f"  Error:\n```\n{exp.error_trace}\n```")
            lines.append("")
        return "\n".join(lines)

    def _hparam_trend_block(self) -> str:
        """Numerical hyperparameter trend tables."""
        completed = self.completed()
        all_hparams: dict[str, list[dict]] = {}
        for exp in completed:
            for k, v in exp.hyperparameters.items():
                if exp.primary_metric() is not None:
                    all_hparams.setdefault(k, []).append({
                        "exp_id": exp.experiment_id,
                        "value": v,
                        "metric": exp.primary_metric(),
                    })

        if not all_hparams:
            return ""

        lines = ["\n## Hyperparameter Trends (numerical)\n"]
        for hparam, entries in sorted(all_hparams.items()):
            lines.append(f"### {hparam}")
            for e in entries:
                lines.append(f"  {e['exp_id']}: {e['value']} → {e['metric']}")
            lines.append("")

        return "\n".join(lines)
