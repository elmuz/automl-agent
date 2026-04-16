"""Unit tests for models."""

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.automl_agent.models import (
    ExperimentDefinition,
    ExperimentHistory,
    ExperimentResult,
    ExperimentStatus,
    ProjectDescription,
    TaskType,
)
from src.automl_agent.tracker.tracker import ExperimentTracker


class TestProjectDescription:
    """Test ProjectDescription model."""

    def test_minimal_valid(self):
        """Minimal required fields."""
        p = ProjectDescription(
            name="test-problem",
            task_type=TaskType.CLASSIFICATION,
            dataset_path="data.csv",
            target_column="label",
            evaluation_metric="accuracy",
            evaluation_direction="maximize",
        )
        assert p.name == "test-problem"
        assert p.evaluation_metric == "accuracy"

    def test_summary(self):
        p = ProjectDescription(
            name="test-problem",
            task_type=TaskType.CLASSIFICATION,
            constraints=["max 1 GPU"],
            target_score=0.80,
        )
        summary = p.summary()
        assert "classification" in summary.lower()
        assert "80" in summary


class TestExperimentDefinition:
    """Test ExperimentDefinition."""

    def test_experiment_id(self):
        exp = ExperimentDefinition(description="Test", hyperparameters={"lr": 0.001})
        assert isinstance(exp.experiment_id, str)
        assert len(exp.experiment_id) == 8

    def test_workdir_resolved(self):
        exp = ExperimentDefinition(
            working_dir="./task/workdir",
            metrics_file="metrics.json",
        )
        assert exp.working_dir.is_absolute()


class TestExperimentResult:
    """Test ExperimentResult."""

    def test_metrics(self):
        res = ExperimentResult(
            experiment_id="abc123",
            status=ExperimentStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            metrics={"primary": 0.85},
        )
        assert res.metrics["primary"] == 0.85

    def test_error_results(self):
        res = ExperimentResult(
            experiment_id="err123",
            status=ExperimentStatus.FAILED,
            started_at=datetime.now(timezone.utc),
        )
        assert res.error_message == "CUDA OOM"


class TestExperimentHistory:
    """Test ExperimentHistory."""

    def test_add_and_get(self):
        history = ExperimentHistory()
        exp = ExperimentResult(
            experiment_id="abc123",
            status=ExperimentStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            metrics={"primary": 0.85},
        )
        history.add(exp)
        assert history.get("abc123") is not None

    def test_best(self):
        history = ExperimentHistory()
        for metric in [0.73, 0.88]:
            history.add(ExperimentResult(
                experiment_id=str(len([0.73, 0.88].index(metric))),
                status=ExperimentStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
            ))
        best = history.best()
        assert best["experiment_id"] == "1"

    def test_recent(self):
        history = ExperimentHistory()
        for i in range(5):
            history.add(ExperimentResult(
                experiment_id=f"exp{i}",
                status=ExperimentStatus.COMPLETED,
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            ))
        rec = history.recent(2)
        assert rec[0].experiment_id == "exp3"
        assert rec[1].experiment_id == "exp4"


class TestExperimentTracker:
    """Test ExperimentTracker."""

    def test_add_persists(self):
        tracker = ExperimentTracker("/tmp/test_history.json")
        tracker.add(ExperimentResult(
            experiment_id="abc",
            status=ExperimentStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
        ))
        assert len(tracker.history) == 1

    def test_update_overwrites(self):
        tracker = ExperimentTracker("/tmp/test_history2.json")
        tracker.add(ExperimentResult(
            experiment_id="abc",
            status=ExperimentStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))
        tracker.update("abc", status=ExperimentStatus.COMPLETED, metrics={"primary": 0.88})
        updated = tracker.history["abc"]
        assert updated.status == ExperimentStatus.COMPLETED
