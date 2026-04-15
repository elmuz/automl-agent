# AutoML Agent

An autonomous ML engineer agent that iteratively searches for the best model by experimenting, analyzing results with an LLM, and applying new strategies to the training code.

## Architecture

```
Orchestrator (this repo, this .git)
    │
    ├──► LLM (free text strategy)
    │
    └──► DataScientistAgent (qwen-code CLI)
             │
             │ operates in:
             ▼
         Adventure Repo (SEPARATE git tree)
         ├── lightning_module.py  ← agent can modify
         ├── datamodule.py        ← hidden via .qwenignore
         ├── requirements.txt     ← hidden via .qwenignore
         └── metrics.json         ← written by training script
```

### Key Design Decisions

- **Two git trees**: Orchestrator code ≠ ML project code. The task repo is a separate repository.
- **Free text LLM**: The LLM responds in natural language. No JSON parsing needed.
- **Structured history**: `ExperimentResult` records `{strategy, hparams, commit, metrics}` — this IS what feeds back into prompts.
- **Perimeter**: `.qwenignore` hides DataModule, environment files. Agent only sees LightningModule.
- **Prompt always re-iterates**: Problem description → all attempted routes → metrics → "what next?"

## Quick Start

```bash
uv sync
python main.py
```

This runs the full loop with mocked LLM, agent, and training.
The task repo is created at `./task/` (mocked git operations).

## Configuration

Edit `config/default.py`:

- **ProjectDescription**: ML task, dataset, metric, constraints
- **ExperimentDefinition**: allowed/forbidden file patterns (agent perimeter)
- **OrchestratorConfig**: max iterations, stopping threshold, task repo path

## How the Loop Works

1. **Build prompt** — problem description (always) + full experiment history
2. **LLM strategy** — free text response proposing next experiment
3. **Create branch** in task repo (separate git tree)
4. **Write .qwenignore** — hides forbidden files from agent
5. **Apply code** — qwen-code CLI modifies LightningModule
6. **Sanity check** — catch errors before full training
7. **Run experiment** — execute training, read metrics from `metrics.json`
8. **Track results** — persist `{strategy, hparams, commit, metrics}` to `history.json`
9. **Tag + prune** — tag experiment, prune old tags
10. **Repeat** until stopping condition

## Next Steps (PoC → Real)

- [ ] Replace `MockLLMProvider` with real LLM
- [ ] Replace `MockDataScientistAgent` with real `qwen` CLI subprocess (positional prompt, not -p)
- [ ] Replace `MockAdventureRepo` with real `git` commands
- [ ] Replace `ExperimentRunner` mock with `subprocess` training + `MetricsReader`
- [ ] Wire real qwen-code: `qwen --system-prompt "..." "instructions"`
- [ ] Wire real git: branch, commit, tag, prune
- [ ] Wire real training execution with timeout + metrics JSON reading
- [ ] Add container execution for resource limits (phase 2)
- [ ] Handle long histories: summarization beyond current compact format

See [AGENTS.md](AGENTS.md) for detailed architecture notes and unresolved design questions.
