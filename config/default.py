"""Orchestrator configuration."""

import os

from src.automl_agent.agent.config import AgentConfig
from src.automl_agent.llm_config import LLMConfig
from src.automl_agent.models import ExperimentDefinition, ProjectDescription, TaskType
from src.automl_agent.orchestrator.core import OrchestratorConfig

PROJECT = ProjectDescription(
    name="example-classification",
    task_type=TaskType.CLASSIFICATION,
    description="Classify samples into categories based on input features.",
    dataset_path="data/train.csv",
    target_column="label",
    evaluation_metric="accuracy",
    evaluation_direction="maximize",
    constraints=["max 1 GPU", "train time < 1h"],
    target_score=0.90,
)

EXPERIMENT_TEMPLATE = ExperimentDefinition(
    framework="pytorch-lightning",
    entry_point="train.py",
    allowed_files=["**/lightning_module.py"],
    forbidden_files=["**/datamodule.py", "requirements.txt", "pyproject.toml"],
)

# --- LLM Configuration ---
# Use vLLM preset for personal tests, or mock for development
LLM = LLMConfig.vllm_preset(api_key=os.environ.get("VLLM_API_KEY", "dummy-key"))

# --- Agent Configuration ---
AGENT = AgentConfig(
    agent_type="mock",  # Change to "qwen-code" when ready
    timeout=300,
)

CONFIG = OrchestratorConfig(
    project=PROJECT,
    experiment_template=EXPERIMENT_TEMPLATE,
    max_iterations=5,
    stopping_metric_threshold=0.90,
    # Task folder: user-provided material (templates are the scaffold)
    task_folder_path="templates",
    # Task repo: SEPARATE git tree for the ML project
    task_repo_path="task",
    base_branch="main",
    history_path="experiments/history.json",
)
