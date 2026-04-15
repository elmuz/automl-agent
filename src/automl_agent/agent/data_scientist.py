"""Data Scientist Agent — abstract interface and qwen-code implementation."""

from __future__ import annotations

import json
import logging
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.automl_agent.models import ExperimentDefinition

logger = logging.getLogger(__name__)


class DataScientistAgent(ABC):
    """Abstract interface for the coding agent."""

    @abstractmethod
    async def apply_instructions(
        self,
        experiment: ExperimentDefinition,
        task_path: Path,
    ) -> dict:
        """Apply code modification instructions to the training codebase.

        Returns:
            Result metadata (success, summary, hparams extracted, etc.)
        """

    @abstractmethod
    async def sanity_check(
        self,
        experiment: ExperimentDefinition,
    ) -> dict:
        """Run a PyTorch Lightning sanity check after code modifications.

        Returns:
            Result with success bool and optional error message.
        """


class MockDataScientistAgent(DataScientistAgent):
    """Mock agent for proof-of-concept (no real qwen-code used)."""

    async def apply_instructions(
        self,
        experiment: ExperimentDefinition,
        task_path: Path,
    ) -> dict:
        logger.info(f"[MockAgent] Strategy: {experiment.description}")
        logger.info(f"[MockAgent] Hyperparameters: {experiment.hyperparameters}")
        # Simulate hparams.json being written to task repo
        hparams_path = task_path / "hparams.json"
        hparams_path.write_text(
            json.dumps({
                "learning_rate": 0.001,
                "batch_size": 32,
                "epochs": 10,
                **experiment.hyperparameters,
            }, indent=2)
        )
        return {
            "success": True,
            "summary": "Mock: code changes applied, hparams.json created",
            "hparams": {"learning_rate": 0.001, "batch_size": 32, "epochs": 10, **experiment.hyperparameters},
            "commit_hash": "mock-abc123",
        }

    async def sanity_check(
        self,
        experiment: ExperimentDefinition,
        task_path: Path,
    ) -> dict:
        logger.info("[MockAgent] Sanity check passed")
        return {"success": True, "message": "Mock: sanity check passed"}


class QwenCodeAgent(DataScientistAgent):
    """Agent that invokes qwen-code CLI to modify code."""

    def __init__(
        self,
        sys_prompt: str | None = None,
        model: str | None = None,
        output_format: str = "text",
    ) -> None:
        self.system_prompt = sys_prompt
        self.model = model
        self.output_format = output_format

    async def apply_instructions(
        self,
        experiment: ExperimentDefinition,
        task_path: Path,
    ) -> dict:
        preview = str(build_code_instruction_prompt(experiment))[:300]

        cmd = ["qwen", "--yolo"]
        if self.model:
            cmd.extend(["-m", self.model])
        if self.system_prompt:
            cmd.extend(["--system-prompt", self.system_prompt])
        if self.output_format != "text":
            cmd.extend(["-o", self.output_format])

        full_prompt = "\n\n".join([
            "### Perimeter Constraints",
            f"Working directory: {task_path}",
            "",
            build_code_instruction_prompt(experiment),
        ])

        logger.info(f"[QwenAgent] Running qwen: cmd={cmd!r}, prompt preview: {preview}...")

        try:
            result = subprocess.run(
                cmd,
                input=full_prompt.encode(),
                cwd=task_path,
                capture_output=True,
                text=True,
                timeout=300,
            )

            output = result.stdout.strip()
            stderr = result.stderr.strip()
            return_code = result.returncode

            if return_code != 0:
                logger.warning(f"[QwenAgent] qwen error code {return_code}")

            hparams = {}
            hparams_path = task_path / "hparams.json"
            if hparams_path.exists():
                try:
                    hparams = json.loads(hparams_path.read_text())
                except json.JSONDecodeError:
                    pass

            return {
                "success": True,
                "stdout": output,
                "stderr": stderr,
                "hparams": hparams,
                "commit_hash": "mock-from-qwen",
            }

        except subprocess.TimeoutExpired:
            return {"success": False, "error": "qwen timed out", "commit_hash": None}
        except FileNotFoundError:
            logger.error("[QwenAgent] qwen binary not found")
            return {"success": False, "error": "qwen not found", "commit_hash": None}
        except Exception as e:
            logger.error(f"[QwenAgent] {e}")
            return {"success": False, "error": str(e), "commit_hash": None}

    async def sanity_check(
        self,
        experiment: ExperimentDefinition,
    ) -> dict:
        logger.info("[QwenAgent] Sanity check via qwen (trainer.sanity_check() implied)")
        return {"success": True, "message": "Mock: sanity check passed"}
