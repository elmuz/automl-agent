"""Unit tests for experiment tracker and prompts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import asyncio
import json
import pytest

from src.automl_agent.llm_provider import MockLLMProvider
from src.automl_agent.models import (
    ExperimentHistory,
    ExperimentResult,
    ExperimentStatus,
)
from src.automl_agent.prompts.templates import (
    build_prompt,
    build_code_prompt,
    history_block,
    problem_block,
)
from src.automl_agent.tracker.tracker import (
    ExperimentTracker,
    MetricsReader,
)


class TestMetricsReader:
    """Test MetricsReader."""

    def test_read_completed(self, tmp_path):
        """read() parses completed training metrics."""
        import json
        
        metrics_path = tmp_path / "metrics.json"
        data = {
            "metrics": {
                "primary": 0.92,
                "accuracy": 0.92,
                "loss": 0.15,
            },
            "status": "completed",
        }
        metrics_path.write_text(json.dumps(data))

        result = MetricsReader.read(metrics_path)
        assert "primary" in result
        assert result["primary"] == 0.92
        assert "accuracy" in result

    def test_read_extracted_metrics(self, tmp_path):
        """read() extracts metrics from JSON."""
        import json
        
        metrics_path = tmp_path / "metrics.json"
        data = {
            "metrics": {"primary": 0.0},
            "status": "failed",
        }
        metrics_path.write_text(json.dumps(data))

        result = MetricsReader.read(metrics_path)
        assert "primary" in result
        assert result["primary"] == 0.0


class TestExperimentTracker:
    """Test experiment tracking and history management."""

    def test_add_persists(self, tmp_path):
        """add() persists experiment to JSON file."""
        tracker = ExperimentTracker(str(tmp_path / "history.json"))
        result = ExperimentResult(
            experiment_id="abc123",
            status=ExperimentStatus.COMPLETED,
            strategy="mock_strategy",
            metrics={"primary": 0.75},
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        tracker.add(result)
        assert len(list(tracker.history.experiments)) >= 1

    def test_update_overwrites(self, tmp_path):
        """update() overwrites existing experiment."""
        tracker = ExperimentTracker(str(tmp_path / "history.json"))

        tracker.add(ExperimentResult(
            experiment_id="update_test",
            status=ExperimentStatus.FAILED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        tracker.update(
            "update_test",
            status=ExperimentStatus.COMPLETED,
            strategy="new_strategy",
            metrics={"primary": 0.85},
        )

        updated = list(tracker.history.experiments)[-1]
        assert updated.status == ExperimentStatus.COMPLETED
        assert updated.experiment_id == "update_test"

    def test_history_file_persistence(self, tmp_path):
        """History is persisted and can be reloaded."""
        tracker = ExperimentTracker(str(tmp_path / "history.json"))

        tracker.add(ExperimentResult(
            experiment_id="persist_test",
            status=ExperimentStatus.COMPLETED,
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        assert str(tmp_path / "history.json").exists()

        # Reload and confirm
        tracker2 = ExperimentTracker(str(tmp_path / "history.json"))
        history = tracker2.history
        experiments = list(history.experiments)
        experiment_ids = [e.experiment_id for e in experiments]
        assert len(experiment_ids) >= 1


class TestMockLLMProvider:
    """Test MockLLMProvider behavior."""

    def test_chat_returns_strategy_response(self):
        """chat() returns free-text strategy."""
        provider = MockLLMProvider()
        provider._iteration = 0

        system = "You are an expert ML engineer."
        user = "Generate a strategy."

        response = asyncio.run(provider.chat(system, user))

        assert len(response) > 0
        assert "Strategy" in response or "strategy" in response.lower()

    @pytest.mark.asyncio
    async def test_chat_returns_different_responses(self):
        """Subsequent calls return different strategies."""
        provider = MockLLMProvider()
        provider._iteration = 0

        resp1 = await provider.chat("test", "test")
        resp2 = await provider.chat("test", "test")

        assert resp1 != resp2


class TestPromptsTemplates:
    """Test prompt template generation."""

    def test_problem_block(self):
        """problem_block() formats problem description with headers."""
        problem = "Classify cat vs dog images"
        block = problem_block(problem)

        assert "## Problem Description" in block
        assert "Classify cat vs dog images" in block

    def test_history_block(self):
        """history_block() creates prompt from ExperimentHistory."""
        tracker = ExperimentTracker(str(Path("/tmp") / "test.json"))
        tracker.add(ExperimentResult(
            experiment_id="exp001",
            status=ExperimentStatus.COMPLETED,
            strategy="baseline MLP",
            metrics={"primary": 0.75},
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        prompt = history_block(tracker.history)

        assert "## Experiment History" in prompt
        assert "exp001" in prompt
        assert "baseline MLP" in prompt

    def test_history_to_prompt_structure(self):
        """to_prompt() creates complete prompt structure."""
        history = ExperimentHistory()
        history.add(ExperimentResult(
            experiment_id="exp001",
            status=ExperimentStatus.COMPLETED,
            strategy="baseline",
            metrics={"primary": 0.70},
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        prompt = history.to_prompt()

        assert "## Problem Description" in prompt
        assert "exp001" in prompt
        assert "## Hyperparameter Trends" in prompt or "## Recent Experiments" in prompt

    def test_build_prompt_assembles_all_sections(self):
        """build_prompt() combines problem, history, hints, and request."""
        history = ExperimentHistory()
        history.add(ExperimentResult(
            experiment_id="exp001",
            status=ExperimentStatus.COMPLETED,
            strategy="test",
            metrics={"primary": 0.75},
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        ))

        prompt = build_prompt(
            problem_text="Cat vs Dog task",
            history=history,
            user_hints="Start small"
        )

        assert "## Problem Description" in prompt
        assert "Cat vs Dog task" in prompt
        assert "## User Hints & Guidelines" in prompt
        assert "Start small" in prompt
        assert "## Experiment History" in prompt
        assert "## What to do next" in prompt

    @pytest.mark.asyncio
    async def test_build_code_prompt_structure(self):
        """build_code_prompt() generates code instructions with perimeter."""
        from src.automl_agent.models import ExperimentDefinition

        exp = ExperimentDefinition(
            description="Increase model capacity",
            strategy_notes="Add deeper network",
            hyperparameters={
                "hidden_size": 256,
                "num_layers": 3,
                "lr": 0.01,
            },
        )

        prompt = build_code_prompt("Cat vs Dog", exp)

        assert "## Modify training code" in prompt
        assert "### Strategy: Increase model capacity" in prompt
        assert "### Context" in prompt
        assert "### Hyperparameters to implement" in prompt
        assert "ALLOWED:" in prompt
        assert "FORBIDDEN:" in prompt
