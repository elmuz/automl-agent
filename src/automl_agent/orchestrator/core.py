"""Orchestrator — drives the autonomous ML experimentation loop.

Loop:
1. Build prompt (project description + experiment history → free text)
2. Ask LLM for strategy (free text response)
3. Create branch in task repo
4. Write .qwenignore (perimeter enforcement)
5. Send instructions to data-scientist-agent (qwen-code)
6. Run sanity check
7. Commit + tag
8. Run experiment (collect metrics from JSON)
9. Record in history.json
10. Return to main branch
11. Check stopping → repeat or prune tags
"""

from __future__ import annotations

import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.automl_agent.agent.data_scientist import DataScientistAgent, MockDataScientistAgent
from src.automl_agent.git_manager import TaskRepo, MockTaskRepo
from src.automl_agent.llm_provider import LLMProvider, MockLLMProvider
from src.automl_agent.models import (
    ExperimentDefinition,
    ExperimentHistory,
    ExperimentResult,
    ExperimentStatus,
    ProjectDescription,
)
from src.automl_agent.prompts.templates import (
    SYSTEM_PROMPT,
    build_code_prompt,
    build_prompt,
)
from src.automl_agent.tracker.tracker import ExperimentTracker

logger = logging.getLogger(__name__)


class OrchestratorConfig:
    def __init__(
        self,
        project: ProjectDescription,
        experiment_template: ExperimentDefinition | None = None,
        max_iterations: int = 10,
        stopping_metric_threshold: float | None = None,
        history_recent_n: int = 5,
        tag_keep_best_n: int = 5,
        tag_keep_last_m: int = 5,
        # Adventure repo: SEPARATE git tree for the ML project
        task_repo_path: str = "task",
        base_branch: str = "main",
        # History lives in orchestrator's own working directory
        history_path: str = "experiments/history.json",
        metrics_file: str = "metrics.json",  # IN task repo
    ) -> None:
        self.project = project
        self.experiment_template = experiment_template or ExperimentDefinition()
        self.max_iterations = max_iterations
        self.stopping_metric_threshold = stopping_metric_threshold
        self.history_recent_n = history_recent_n
        self.tag_keep_best_n = tag_keep_best_n
        self.tag_keep_last_m = tag_keep_last_m
        self.task_repo_path = task_repo_path
        self.base_branch = base_branch
        self.history_path = history_path
        self.metrics_file = metrics_file


class ExperimentRunner:
    """Runs training and reads metrics from JSON file."""

    def __init__(
        self,
        task_repo_path: str | Path,
        metrics_file: str = "metrics.json",
    ) -> None:
        self.task_repo_path = Path(task_repo_path)
        self.metrics_file = metrics_file
        self._run_count = 0

    async def run(self, experiment: ExperimentDefinition) -> dict[str, float]:
        self._run_count += 1
        metrics_path = self.task_repo_path / self.metrics_file
        logger.info(f"[Runner] Experiment {experiment.experiment_id} | hparams: {experiment.hyperparameters}")
        logger.info(f"[Runner] Metrics file: {metrics_path}")

        # TODO: real execution
        # subprocess.run(
        #     [sys.executable, experiment.entry_point],
        #     cwd=self.task_repo_path,
        #     timeout=3600,
        # )
        # return MetricsReader.read(metrics_path)

        # Mock
        import random
        base = 0.5 + (self._run_count * 0.08) + random.uniform(0, 0.05)
        return {
            "primary": min(base, 0.95),
            "loss": max(1.0 - base, 0.05),
            "accuracy": min(base, 0.95),
        }


class Orchestrator:
    def __init__(
        self,
        config: OrchestratorConfig,
        llm_provider: LLMProvider | None = None,
        agent: DataScientistAgent | None = None,
        runner: ExperimentRunner | None = None,
        tracker: ExperimentTracker | None = None,
        task_repo: TaskRepo | None = None,
    ) -> None:
        self.config = config
        self.llm = llm_provider or MockLLMProvider()
        self.agent = agent or MockDataScientistAgent()
        self.task = task_repo or MockTaskRepo(
            repo_path=config.task_repo_path,
            base_branch=config.base_branch,
        )
        self.runner = runner or ExperimentRunner(
            task_repo_path=config.task_repo_path,
            metrics_file=config.metrics_file,
        )
        # Tracker with history in orchestrator's working dir, not task repo
        self.tracker = tracker or ExperimentTracker(config.history_path)
        self.history = self.tracker.history

    def _should_stop(self) -> bool:
        if len(self.history.experiments) >= self.config.max_iterations:
            logger.info("Stop: max iterations reached")
            return True

        threshold = self.config.stopping_metric_threshold
        if threshold is not None:
            best = self.history.best(self.config.project.evaluation_direction)
            if best and best.primary_metric() is not None:
                score = best.primary_metric() or 0
                if self.config.project.evaluation_direction == "maximize" and score >= threshold:
                    logger.info(f"Stop: metric {score} >= threshold {threshold}")
                    return True
                elif self.config.project.evaluation_direction == "minimize" and score <= threshold:
                    logger.info(f"Stop: metric {score} <= threshold {threshold}")
                    return True
        return False

    async def _run_iteration(self) -> ExperimentResult:
        n = len(self.history.experiments) + 1
        project = self.config.project
        logger.info(f"=== Iteration {n} ===")

        # 1. Build prompt: project + history (always re-iterated)
        prompt = build_prompt(project, self.history)

        # 2. Ask LLM — free text response
        logger.info("Asking LLM for strategy...")
        llm_response = await self.llm.chat(SYSTEM_PROMPT, prompt)
        logger.info(f"LLM: {llm_response[:300]}...")

        # 3. Create experiment definition
        #    The LLM response is free text — we record it as strategy context
        experiment = ExperimentDefinition(
            description=f"LLM iteration {n}",
            strategy_notes=llm_response,
            hyperparameters={},  # LLM doesn't output structured hparams
            working_dir=str(self.task.repo_path),
            entry_point=self.config.experiment_template.entry_point,
            framework=self.config.experiment_template.framework,
            allowed_files=self.config.experiment_template.allowed_files,
            forbidden_files=self.config.experiment_template.forbidden_files,
        )

        # 4. Create branch in task repo (separate git tree)
        branch_name = f"exp-{experiment.experiment_id}"
        self.task.create_branch(branch_name)

        # 5. Write .qwenignore for perimeter enforcement
        self.task.write_qwenignore(experiment.forbidden_files)

        # 6. Send instructions to data-scientist-agent (qwen-code)
        code_prompt = build_code_prompt(project, experiment)
        logger.info("Sending instructions to data-scientist-agent...")
        try:
            agent_result = await self.agent.apply_instructions(experiment, self.task.repo_path)
            logger.info(f"Agent: {agent_result.get('summary', 'unknown')}")
        except Exception as e:
            logger.error(f"Agent failed: {e}")
            self.task.checkout(self.config.base_branch)
            return ExperimentResult(
                experiment_id=experiment.experiment_id,
                status=ExperimentStatus.FAILED,
                strategy=experiment.description,
                error_message=f"Agent failed: {e}",
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )

        # 7. Sanity check
        logger.info("Running sanity check...")
        sanity = await self.agent.sanity_check(experiment, self.task.repo_path)
        if not sanity.get("success"):
            msg = sanity.get("message", "unknown")
            logger.warning(f"Sanity check failed: {msg}")
            commit_hash = self.task.commit(f"exp-{experiment.experiment_id} (sanity failed)")
            self.task.tag(f"exp-{experiment.experiment_id}", commit_hash)
            self.task.checkout(self.config.base_branch)

            result = ExperimentResult(
                experiment_id=experiment.experiment_id,
                status=ExperimentStatus.SANITY_FAILED,
                strategy=experiment.description,
                commit_hash=commit_hash,
                error_message=msg,
                error_trace=msg,
                started_at=datetime.now(timezone.utc),
                completed_at=datetime.now(timezone.utc),
            )
            self.tracker.add(result)
            return result

        # 8. Commit + tag
        commit_hash = self.task.commit(f"exp-{experiment.experiment_id}: {experiment.description}")
        self.task.tag(f"exp-{experiment.experiment_id}", commit_hash)

        # 9. Run experiment
        result = ExperimentResult(
            experiment_id=experiment.experiment_id,
            status=ExperimentStatus.RUNNING,
            strategy=experiment.description,
            commit_hash=commit_hash,
            started_at=datetime.now(timezone.utc),
        )
        self.tracker.add(result)

        try:
            metrics = await self.runner.run(experiment)
            result.status = ExperimentStatus.COMPLETED
            result.metrics = metrics
            result.completed_at = datetime.now(timezone.utc)
        except Exception as e:
            error_trace = traceback.format_exc()
            result.status = ExperimentStatus.FAILED
            result.error_message = str(e)
            result.error_trace = error_trace
            result.completed_at = datetime.now(timezone.utc)
            logger.error(f"Experiment {experiment.experiment_id} failed: {e}")

        # Update
        dump = result.model_dump()
        dump.pop("experiment_id", None)
        self.tracker.update(result.experiment_id, **dump)

        # 10. Return to main
        self.task.checkout(self.config.base_branch)

        return result

    async def run(self) -> ExperimentHistory:
        project = self.config.project
        logger.info(f"Starting orchestrator: {project.name}")
        logger.info(f"Project: {project.summary()}")
        logger.info(f"Adventure repo: {self.task.repo_path}")
        logger.info(f"Max iterations: {self.config.max_iterations}")

        # Ensure task repo exists
        self.task.init_if_needed()

        while not self._should_stop():
            result = await self._run_iteration()
            logger.info(f"Result: {result.short_summary()}")

        # Prune tags — keep best N + last M
        best = self.history.best(project.evaluation_direction)
        keep_ids: set[str] = set()
        if best:
            keep_ids.add(best.experiment_id)
        for exp in self.history.recent(self.config.tag_keep_last_m):
            keep_ids.add(exp.experiment_id)

        logger.info(f"Pruning tags (keeping {len(keep_ids)})...")
        deleted = self.task.prune_tags(prefix="exp-", keep_ids=keep_ids)
        if deleted:
            logger.info(f"Pruned: {deleted}")

        logger.info("=== Loop finished ===")
        return self.history
