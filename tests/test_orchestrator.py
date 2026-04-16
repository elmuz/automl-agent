"""Unit tests for the Orchestrator and ExperimentTracker."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pytest

from src.automl_agent.models import (
    ExperimentDefinition,
    ExperimentResult,
    ExperimentStatus,
    ProjectDescription,
    TaskType,
)
from src.automl_agent.orchestrator.core import (
    ExperimentRunner,
    OrchestratorConfig,
)
from src.automl_agent.tracker.tracker import (
    ExperimentTracker,
    MetricsReader,
)


class TestMetricsReader:
    """Test metrics reading from JSON files."""

    def test_read_completed_metrics(self, tmp_path):
        """read() parses completed training metrics."""
        import json
        
        metrics_path = tmp_path / "metrics.json"
        metrics_path.write_text(json.dumps({
            "metrics": {
                "primary": 0.92,
                "accuracy": 0.92,
                "loss": 0.15,
            },
            "status": "completed",
        }))

        data = MetricsReader.read(metrics_path)
        assert "primary" in data
        assert data["primary"] == 0.92
        assert "accuracy" in data

    def test_read_failed_metrics(self, tmp_path):
        """read() parses failed training metrics."""
        import json
        
        metrics_path = tmp_path / "metrics.json"
        metrics_path.write_text(json.dumps({
            "metrics": {"primary": 0.0},
            "status": "failed",
        }))

        data = MetricsReader.read(metrics_path)
        assert "primary" in data
        assert data["primary"] == 0.0


class TestExperimentTracker:
    """Test experiment tracking and history management."""

    def test_add_persists(self, tmp_path):
        """add() persists experiment to JSON file."""
        tracker = ExperimentTracker(str(tmp_path / "history.json"))
        result = ExperimentResult(
            experiment_id="abc123",
            status=ExperimentStatus.COMPLETED,
            strategy="Test strategy",
            metrics={"primary": 0.75},
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        tracker.add(result)
        assert len(list(tracker.history.experiments)) >= 1

    def test_update_overwrites(self, tmp_path):
        """update() overwrites existing experiments."""
        tracker = ExperimentTracker(str(tmp_path / "history.json"))

        tracker.add(ExperimentResult(
            experiment_id="abc123",
            status=ExperimentStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        tracker.update(
            "abc123",
            status=ExperimentStatus.COMPLETED,
            strategy="updated",
            metrics={"primary": 0.88},
        )

        updated = list(tracker.history.experiments)[-1]
        assert updated.status == ExperimentStatus.COMPLETED


class TestExperimentRunner:
    """Test ExperimentRunner."""

    @pytest.mark.asyncio
    async def test_mock_alternates_metrics(self, tmp_path):
        """Mock runner alternates between training phases."""
        runner = ExperimentRunner(str(tmp_path / "task"), "metrics.json")
        runner._run_count = 0

        result = await runner.run(ExperimentDefinition())

        assert "primary" in result
        assert isinstance(result["primary"], float)
        assert 0.0 <= result["primary"] <= 1.0

    @pytest.mark.asyncio
    async def test_metrics_file_written(self, tmp_path):
        """runner() writes metrics.json to task repo."""
        task_dir = tmp_path / "task"
        metrics_file = "metrics.json"

        runner = ExperimentRunner(str(task_dir), metrics_file)
        result = await runner.run(ExperimentDefinition())
        assert (task_dir / metrics_file).exists()


class TestOrchestratorBasics:
    """Test basic Orchestrator functionality."""

    @pytest.mark.skip(reason="Requires real git repo and vLLM API")
    async def test_run_single_iteration(self, tmp_path):
        """Single iteration: build prompt → LLM → agent → metrics."""
        from src.automl_agent.models import ProjectDescription, TaskType
        from src.automl_agent.orchestrator.core import Orchestrator
        
        config = OrchestratorConfig(
            project=ProjectDescription(
                name="test",
                task_type=TaskType.CLASSIFICATION,
                dataset_path="data.csv",
                target_column="label",
            ),
            task_folder_path="templates",
            task_repo_path=str(tmp_path / "task"),
            history_path=str(tmp_path / "experiments" / "history.json"),
            max_iterations=1,
        )
        orchestrator = Orchestrator(config)
        history = await orchestrator.run_iteration()
        assert len(orchestrator.history.experiments) >= 1


class TestOrchestratorConfig:
    """Test Orchestrator configuration."""

    def test_minimal_config(self):
        """Minimal config with only required fields."""
        config = OrchestratorConfig(
            project=ProjectDescription(name="test", task_type=TaskType.CLASSIFICATION),
            task_folder_path="templates",
            task_repo_path="task",
            history_path="experiments/history.json",
        )
        assert config.task_folder_path == "templates"
        assert config.max_iterations == 10
