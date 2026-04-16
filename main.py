"""AutoML Agent — Main entry point.

Usage:
    uv run python main.py                              # uses defaults from config/default.py
    uv run python main.py --task-folder my_task        # override task folder
    uv run python main.py --task-folder my_task --max-iterations 20
    uv run python main.py --task-folder my_task --llm openai-compatible --llm-base-url http://localhost:8000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from config.default import AGENT, CONFIG, EXPERIMENT_TEMPLATE, LLM
from src.automl_agent.agent.data_scientist import (
    MockDataScientistAgent,
    QwenCodeAgent,
)
from src.automl_agent.llm_provider import (
    MockLLMProvider,
    OpenAICompatibleProvider,
)
from src.automl_agent.models import ProjectDescription, TaskType
from src.automl_agent.orchestrator.core import Orchestrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoML Agent Orchestrator")
    parser.add_argument(
        "--task-folder",
        type=str,
        default=None,
        help="Path to the task folder (overrides config)",
    )
    parser.add_argument(
        "--task-repo-path",
        type=str,
        default=None,
        help="Path for the task git repo (default: 'task')",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum number of experiment iterations",
    )
    parser.add_argument(
        "--target-metric",
        type=float,
        default=None,
        help="Stop when primary metric reaches this threshold",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=None,
        help="Path for experiment history JSON",
    )
    # LLM overrides
    parser.add_argument("--llm", type=str, choices=["mock", "openai-compatible"], default=None)
    parser.add_argument("--llm-base-url", type=str, default=None)
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--llm-api-key", type=str, default=None)
    # Agent overrides
    parser.add_argument("--agent", type=str, choices=["mock", "qwen-code"], default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace):
    """Build orchestrator config, overriding defaults with CLI args."""
    task_folder = args.task_folder or CONFIG.task_folder_path
    task_repo = args.task_repo_path or CONFIG.task_repo_path

    config = CONFIG.__class__(
        project=ProjectDescription(
            name=os.path.basename(os.path.abspath(task_folder)),
            task_type=TaskType.CLASSIFICATION,  # TODO: detect from PROBLEM.md
            description="",  # Filled by PROBLEM.md at runtime
            evaluation_metric="accuracy",
            evaluation_direction="maximize",
        ),
        experiment_template=EXPERIMENT_TEMPLATE,
        max_iterations=args.max_iterations or CONFIG.max_iterations,
        stopping_metric_threshold=args.target_metric or CONFIG.stopping_metric_threshold,
        task_folder_path=task_folder,
        task_repo_path=task_repo,
        history_path=args.history_path or CONFIG.history_path,
    )
    return config


def build_llm(args: argparse.Namespace):
    provider_type = args.llm or LLM.provider_type
    if provider_type == "openai-compatible":
        return OpenAICompatibleProvider(
            api_key=args.llm_api_key or LLM.api_key or os.environ.get("VLLM_API_KEY", ""),
            base_url=args.llm_base_url or LLM.base_url,
            model=args.llm_model or LLM.model,
            max_tokens=LLM.max_tokens,
            temperature=LLM.temperature,
        )
    return MockLLMProvider()


def build_agent(args: argparse.Namespace):
    agent_type = args.agent or AGENT.agent_type
    if agent_type == "qwen-code":
        return QwenCodeAgent(
            sys_prompt=AGENT.system_prompt,
            model=AGENT.model,
            output_format=AGENT.output_format,
        )
    return MockDataScientistAgent()


async def async_main() -> None:
    args = parse_args()
    config = build_config(args)
    llm = build_llm(args)
    agent = build_agent(args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    orchestrator = Orchestrator(config, llm_provider=llm, agent=agent)
    history = await orchestrator.run()

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    for exp in history.experiments:
        print(f"\n  {exp.experiment_id}: {exp.status.value}")
        if exp.metrics:
            print(f"    Metrics: {exp.metrics}")
        if exp.error_message:
            print(f"    Error: {exp.error_message}")

    best = history.best(config.project.evaluation_direction)
    if best:
        print(f"\n  Best: {best.experiment_id} (primary={best.primary_metric()})")

    print(f"\n  Tags: {len(orchestrator.task.get_tags())} remaining")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
