"""Composable prompt templates.

The prompt always follows this structure:
1. Problem description (from PROBLEM.md, always re-iterated)
2. User hints (initial guidance for first iterations)
3. Experiment history (all attempted routes + metrics)
4. Request for next experiment
"""

from src.automl_agent.models import ExperimentDefinition, ExperimentHistory, ProjectDescription

# ---------------------------------------------------------------------------
# System prompt — role + perimeter constraints
# ---------------------------------------------------------------------------

PERIMETER_RULES = """\
You operate within a PyTorch Lightning project. Your scope:

ALLOWED — modify these:
- LightningModule: model architecture, layers, forward pass
- training_step, validation_step, test_step logic
- Optimizer configuration and hyperparameters
- Learning rate schedulers
- PyTorch Lightning callbacks
- Loss functions and regularization

FORBIDDEN — treat as black boxes:
- DataModule: dataset loading, splitting, preprocessing, transforms
- Environment: requirements.txt, pyproject.toml, Dockerfile
- Trainer config: GPUs, precision, distributed strategy

The .qwenignore file hides forbidden files from you.
Do not attempt to modify them.
"""

SYSTEM_PROMPT = (
    "You are an expert machine learning engineer. "
    "Your role is to iteratively optimize a PyTorch Lightning experiment. "
    "You will be given the project description, experiment history, and asked to propose the next step. "
    "Analyze what worked and what didn't. Propose a specific strategy with concrete hyperparameter values.\n\n"
    f"{PERIMETER_RULES}"
)

# ---------------------------------------------------------------------------
# Prompt parts
# ---------------------------------------------------------------------------

def problem_block(problem_text: str) -> str:
    """Full problem description from PROBLEM.md (always re-iterated)."""
    return f"## Problem Description\n\n{problem_text.strip()}"


def hints_block(hints: str | None) -> str:
    """User-provided hints/initial guidance (included when available)."""
    if not hints:
        return ""
    return f"## User Hints & Guidelines\n\n{hints.strip()}"


def history_block(history: ExperimentHistory) -> str:
    """All attempted routes with metrics — the structured JSON-like part."""
    return history.to_prompt()


NEXT_EXPERIMENT_REQUEST = """\
## What to do next

Propose the next experiment. Be specific:
- Which hyperparameters to change and to what values (use numbers, not "small"/"large")
- What code changes to make in the LightningModule
- Why you think this will help based on the trends above

Respond with:
1. Your reasoning (analysis of past experiments)
2. The strategy (one-line description of what to try)
3. The code instructions (specific changes to make in the LightningModule)
"""


def build_prompt(
    problem_text: str,
    history: ExperimentHistory,
    user_hints: str | None = None,
) -> str:
    """Assemble the complete prompt — problem + hints + history + request."""
    parts = [
        problem_block(problem_text),
    ]
    hints = hints_block(user_hints)
    if hints:
        parts.append(hints)
    parts.append(history_block(history))
    parts.append(NEXT_EXPERIMENT_REQUEST)
    return "\n\n".join(parts)


def build_code_prompt(problem_text: str, experiment: ExperimentDefinition) -> str:
    """Prompt for the data-scientist-agent (qwen-code) to apply changes.

    This runs in the task repo context with .qwenignore already set.
    """
    allowed = "\n".join(f"  ALLOWED: {p}" for p in experiment.allowed_files)
    forbidden = "\n".join(f"  FORBIDDEN: {p}" for p in experiment.forbidden_files)

    return (
        f"## Modify training code\n\n"
        f"### Context\n\n{problem_text[:500]}\n\n"
        f"### Strategy: {experiment.description}\n\n"
        f"### Hyperparameters to implement\n\n"
    ) + (
        "\n".join(f"- {k} = {v}" for k, v in experiment.hyperparameters.items())
        if experiment.hyperparameters
        else "No specific hyperparameters set — use your judgment."
    ) + (
        f"\n\n### File perimeter\n\n"
        f"{allowed}\n{forbidden}\n\n"
        f"Apply the minimal changes needed to implement the strategy above. "
        f"After making changes, write `hparams.json` at the repo root "
        f"with the hyperparameters you implemented.\n"
    )
