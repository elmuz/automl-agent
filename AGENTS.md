# AutoML Agent — Project Summary

## What This Is

An **autonomous ML engineer agent** that iteratively searches for the best model for a given task. It runs experiments, collects metrics, consults an LLM for expert feedback, proposes new strategies/hyperparameters, codes them, and repeats — until a stopping condition is met.

## Architecture (High-Level)

```
┌─────────────────────┐
│   Orchestrator      │  ← The "manager" agent (this project)
│   (ExperimentLoop)  │
└──────┬──────────────┘
       │
       │ 1. Analyze results, decide next step
       │ 2. Generate instruction prompt
       ▼
┌─────────────────────┐
│ DataScientistAgent  │  ← Coding agent (e.g. qwen-code CLI)
│  (modifies code)    │     PERIMETER: LightningModule only
└──────┬──────────────┘
       │
       │ 3. Modify training code (new git branch)
       ▼
┌─────────────────────┐
│  Training Codebase  │  ← PyTorch Lightning project
│  (experiment dir)   │     DataModule & env are READ-ONLY
└──────┬──────────────┘
       │
       │ 4. Execute training (container with resource limits)
       ▼
┌─────────────────────┐
│  Experiment Tracker │  ← JSON log: {strategy, hparams, commit, metrics}
└─────────────────────┘
```

## Core Loop (Minimal Iteration)

1. **Build prompt** → aggregate: project context + N recent experiments + summary of all history
2. **LLM decision** → propose new strategy / hyperparameters / architecture changes
3. **Code changes** → DataScientistAgent applies changes to LightningModule (on a git branch)
4. **Run experiment** → execute training in container with resource limits
5. **Collect metrics** → log to experiment tracker (strategy, hparams, commit hash, test metrics)
6. **Check stopping** → max iterations, target metric, diminishing returns
7. **Repeat** until stopping condition met

## Design Decisions (Confirmed)

### Agent Perimeter
- **ALLOWED**: Modify `LightningModule` — model architecture, layers, forward pass, optimizer config, loss functions, callbacks, training/validation/test step logic
- **FORBIDDEN**: `DataModule` (dataset/splits/transforms), environment (libs/versions), Trainer config (gpus/precision)
- **ENFORCEMENT**: `.qwenignore` hides forbidden files from the agent. Git diff validation catches any violations.
- **Training strategies** (callbacks, early stopping, etc.) are allowed as long as they stay within LightningModule

### Agent Interface
- **qwen-code CLI**: positional argument, not `-p` (deprecated). Call: `qwen --system-prompt "..." "instructions"`
- Working directory: the task repo (where `.qwenignore` lives)
- Agent has no visibility of dataset configuration, environment, or trainer setup

### Experiment Record
Each experiment is: `{strategy (text), hparams (free-form dict), commit_hash, metrics (JSON)}`
- No JSON parsing of LLM response needed — the structured part is the history itself
- Free text LLM response is recorded as `strategy_notes`

### Two Git Trees
- **This repo** (`.git`): orchestrator code, agent interface, prompt templates
- **Adventure repo** (separate `.git`): ML project code, training scripts, experiment branches/tags
- Orchestrator manages the task repo: init, branch per experiment, tag, prune

### Prompt Structure
The prompt ALWAYS includes:
1. Problem description (re-iterated every time)
2. Full experiment history (summary of all routes + detailed recent + hparam trends)
3. Request for next experiment

### LLM Context Strategy
- **Moving window**: Last N experiments for trend analysis (e.g., "lr=0.001 → 0.61, lr=0.01 → 0.70")
- **Summarization**: Compressed summary of older experiments to avoid dead-end routes
- Both needed: window tells *trend*, summary tells *what not to repeat*

### Isolation & Reproducibility
- Git branch per experiment (created from main, changes applied, metrics collected)
- Container execution with resource limits (GPU memory, CPU, no fork-bombs)
- Environment frozen per branch (requirements.txt / lockfile captured)

### Framework
- **PyTorch Lightning** — `LightningModule` is the agent's playground
- LLM must be explicitly told about this perimeter when giving advice

### DataScientistAgent Interface
- Subprocess invocation of qwen-code CLI (simpler to maintain, no API dependency)
- Prompt-based instructions with clear file-perimeter constraints

## Key Components

| Component | Responsibility |
|-----------|---------------|
| `Orchestrator` | Manages the loop, builds prompts, invokes agents, tracks state |
| `DataScientistAgent` | Receives instructions → modifies training code (delegates to qwen-code or similar) |
| `ProjectDescription` | ML task definition: dataset, objective, constraints, evaluation metric |
| `ExperimentDefinition` | Training environment config, dataset spec, training script entry point |
| `ExperimentTracker` | Machine-readable log of all experiments (JSON) |

## Open Questions / Areas to Clarify

1. **Stopping conditions**: What signals end the loop? (max iterations, metric threshold, timeout, cost budget, diminishing returns?)
2. **Experiment isolation**: Should each iteration run in a fresh environment, or mutate the same codebase?
3. **Parallel experiments**: Can we run multiple experiments in parallel, or strictly sequential?
4. **LLM context window**: How do we handle long experiment histories? Summarization? Rolling window?
5. **Safety / constraints**: Should the agent be prevented from trying certain things (e.g., exploding GPU memory)?
6. **Experiment definition format**: YAML? JSON? Python config (dataclass/pydantic)? Pydantic is preferred for validation + AI parsability.
7. **Metric collection**: Where do metrics come from? stdout parsing? Callback? MLflow/W&B integration?
8. **Rollback**: If a code change breaks training, should we rollback to last known-good state?
9. **Human-in-the-loop**: Should there be approval gates before the agent modifies code?
10. **Reproducibility**: Seed management, versioning of experiments.

## Technology Decisions (Implemented)

- **Config/ExperimentDefinition**: Pydantic — validates, serializes to JSON, AI-friendly ✓
- **Experiment tracking**: JSON file (`experiments/history.json`, append-only) ✓
- **LLM interface**: Abstract provider interface (openai-compatible, anthropic, local models) — `MockLLMProvider` for PoC ✓
- **Agent interface**: Abstract `DataScientistAgent` class with `QwenCodeAgent` implementation invoking `qwen --yolo` ✓
- **Training framework**: PyTorch Lightning — `LightningModule` is the agent's playground ✓

## Technology Decisions (Tentative)


## Next Steps (Skeleton → PoC)

- [ ] Define Pydantic models for `ProjectDescription`, `ExperimentDefinition`, `ExperimentResult` ✓
- [ ] Implement `Orchestrator` class with the core loop ✓
- [ ] Implement `DataScientistAgent` that calls qwen-code programmatically ✓
  - Interface: `apply_instructions(experiment, task_path) → dict`
  - Implementation: `QwenCodeAgent` subclasses `MockDataScientistAgent`
  - Mock writes `hparams.json` to task repo
- [ ] Build composable prompt templates ✓
  - `build_prompt(project, history)` — always re-iterates problem description
  - `to_prompt(history)` — renders summary + detailed recent + hparam trends
- [ ] Add experiment runner (mock done, real subprocess pending) ✓
- [ ] Wire up LLM provider (mock done, real impl pending) ✓
- [ ] Build end-to-end PoC with mocked training ✓
  - **POC Verified:** 5 iterations: 0.60 → 0.92 convergence, tags cleared
- [ ] Wire up git branch/tag lifecycle (mock done, real impl pending) ✓
- [ ] Add `.qwenignore` perimeter enforcement ✓
  - Written at start of each iteration to `task/.qwenignore`
  - Includes: `**/datamodule.py`, `**/data.py`, `requirements.txt`, etc.
- [ ] Implement real `qwen-code` CLI subprocess wrapper ✓
  - `qwen --yolo ...` (positional prompt, not deprecated `-p`)
  - Reads `task/hparams.json` for structured hparams
- [ ] Implement real `subprocess` experiment runner with timeout
- [ ] Implement real `MetricsReader` that reads JSON from training script
- [ ] Implement real git commands (currently MockGitManager)
- [ ] Add container execution for resource limits (phase 2)
- [ ] Add experiment history summarization (beyond current compact summary)
- [ ] Add tag pruning to main.py after loop ✓

## Progress Log — Session #{PYMICAL_CURRENT_SESSION}

### Completed Components

#### 1. Data Models (`src/automl_agent/models.py`)
- `ProjectDescription`: ML task definition (task_type, dataset_path, target_column, evaluation_metric, evaluation_direction, constraints, etc.)
- `ExperimentDefinition`: Training environment config with perimeter constraints (`allowed_files`, `forbidden_files`)
- `ExperimentResult`: `{strategy, hyperparameters, commit_hash, metrics, error_trace, started_at, completed_at}`
- `ExperimentHistory`: Append-only log with `.to_prompt()` method for LLM context
  - `.to_prompt()` outputs: problem recap → all routes (aged) → detailed recent N → hparam trends
  - `.recent(n)` — last N experiments for trend analysis
  - `.completed()`, `.failed()` — filters by status
  - `.hparam_trend(param)` — extract numerical trends for LLM reasoning
- Summary: `primary_metric()`, `short_summary()`

#### 2. Git Management (`src/automl_agent/git_manager.py`)
- **Two Git Trees**: Orchestrator's `.git` ≠ Adventure repo's `.git`
- `AdventureRepo` / `MockAdventureRepo`:
  - `init_if_needed()` — creates task repo, adds empty commit
  - `create_branch(name)` — creates experiment branch
  - `commit(message)` → `str` — returns commit hash
  - `tag(name, ref)` — tags experiment
  - `write_qwenignore(patterns)` — writes `.qwenignore` to enforce perimeter
  - `get_tags()` — list all tags
  - `prune_tags(prefix, keep_ids)` — keeps best N + last M examples
- Real `AdventureRepo` uses `subprocess.run(git ...)`, mock logs to console

#### 3. LLM Provider (`src/automl_agent/llm_provider.py`)
- `LLMProvider` (ABC) — `chat(system, user) → str`
- `MockLLMProvider` — free-text responses (no JSON)
  - Cycles through 3 pre-defined strategies
  - Logs iteration count for debugging

#### 4. DataScientistAgent (`src/automl_agent/agent/data_scientist.py`)
- `DataScientistAgent` (ABC):
  - `apply_instructions(experiment, task_path) → dict`
  - `sanity_check(experiment, task_path) → dict`
- `MockDataScientistAgent`:
  - Writes `task/hparams.json` with extracted hyperparameters
  - Logs strategy and hparams
- `QwenCodeAgent`:
  - Calls `qwen --yolo ...` (positional prompt, not `-p`)
  - Reads `task/hparams.json` after modification
  - Returns `{stdout, stderr, hparams, commit_hash}`
  - Handles timeout, FileNotFoundError, JSON errors

#### 5. Experiment Runner (`src/automl_agent/orchestrator/core.py`)
- `ExperimentRunner`:
  - Runs the training experiment
  - Reads metrics from JSON file written at the end
  - Mock returns progressively better metrics (0.5 + 0.08 * run_count + random)
  - Note: Real runner would use `subprocess.run([python, entry_point], cwd=task_repo, timeout=3600)`

#### 6. Metrics Reader (`src/automl_agent/tracker/tracker.py`)
- `MetricsReader.read(path)` — reads JSON metrics file
  - Contract: `{metrics: {"primary": 0.92, "accuracy": 0.92, "loss": 0.15}, status: "completed"}`
- `ExperimentTracker`:
  - `add(result)` — append and persist to `experiments/history.json`
  - `update(id, **kwargs)` — update existing experiment
  - Note: History lives in orchestrator's working directory, NOT in task repo

#### 7. Prompt Templates (`src/automl_agent/prompts/templates.py`)
- Perimeter constraints embedded in system prompt:
  - ALLOWED: `LightningModule` (arch, optimizer, loss, callback)
  - FORBIDDEN: `DataModule`, environment files, trainer config
- `build_prompt(project, history)` — assembles full prompt:
  1. Project description (re-iterated every time)
  2. Experiment history (via `history.to_prompt()`)
  3. "What next?" request
- `build_code_instruction_prompt(experiment)` — for qwen-agent
  - Strategy text
  - Hyperparameters to extract
  - File perimeter (allowed/forbidden)
  - Concrete code instructions
  - hparams.json output contract

#### 8. Orchestrator (`src/automl_agent/orchestrator/core.py`)
- `OrchestratorConfig`:
  - `project`: ProjectDescription (task, dataset, metric, constraints)
  - `experiment_template`: ExperimentDefinition (allowed/forbidden files)
  - `task_repo_path`: Where the ML project lives (default: "task")
  - `history_path`: Where experiment history is stored (default: "experiments/history.json")
- `Orchestrator`:
  - `run()` → async loop
  - `_run_iteration()`:
    1. Build prompt (problem + history)
    2. Ask LLM for strategy (free text)
    3. Create `task` branch
    4. Write `task/.qwenignore` (perimeter enforcement)
    5. Call `agent.apply_instructions(experiment, task_path)`
    6. Call `agent.sanity_check()` (PyTorch Lightning magic method)
    7. Commit and tag branch
    8. Run experiment (mock writes metrics)
    9. Read metrics from `task/metrics.json`
    10. Record to `history.json`
    11. Prune old tags
    12. Return to main branch
  - `_should_stop()`:
    - Max iterations
    - Target metric threshold
    - Diminishing returns (not yet)
- PoC result: 5 iterations, 0.60 → 0.92, tagged and pruned

- [ ] Define Pydantic models for `ProjectDescription`, `ExperimentDefinition`, `ExperimentResult` ✓
- [ ] Implement `Orchestrator` class with the core loop ✓
- [ ] Implement `DataScientistAgent` that calls qwen-code programmatically (interface done, real impl pending)
- [ ] Build composable prompt templates ✓
- [ ] Add experiment runner (mock done, real subprocess pending)
- [ ] Wire up LLM provider (mock done, real impl pending)
- [ ] Build end-to-end PoC with mocked training ✓
- [ ] Wire up git branch/tag lifecycle (mock done, real impl pending)
- [ ] Implement real `qwen-code` CLI subprocess wrapper ✓
- [ ] Implement real `subprocess` experiment runner with timeout
- [ ] Implement real `MetricsReader` that reads JSON from training script
- [ ] Implement real git commands (currently MockGitManager)
- [ ] Add container execution for resource limits (phase 2)
- [ ] Add experiment history summarization (beyond current compact summary)
- [ ] Add tag pruning to main.py after loop ✓

### Fork-Trace for Next Session (May 2026)

**PoC Verified and Working:**
- Loop runs end-to-end (5 iterations: 0.60 → 0.92)
- Architecture: two git trees, separate for orchestrator vs ML project
- LLM responds in free text; history is the structured JSON feed
- Agent interface: `apply_instructions(task_path)`, `sanity_check(task_path)`
- All components mocked except qwen API; PoC demonstrates loop structure
- Tag pruning works (orphaned tags deleted)

**For Next Session (Bridge to Real qwen):**
- You already have the structure; just need qwen API quota
- Mock agent reads from `task/hparams.json` / `task/metrics.json`
- Replace MockLLMProvider with real LLM call
- Replace MockDataScientistAgent with real qwen-code subprocess
- Wire real git (vs MockGitManager)
- Wire real training runner with timeout (vs mock metrics)
- Validate hparams trends actually help LLM (not just random strategies)

### Open Questions / Design Decisions

1. **Stopping conditions**: What signals end the loop?
   - Proposed: max iterations, target metric threshold, timeout
   - Not yet: diminishing returns detection

2. **Experiment isolation**: Fresh environment per iteration or same codebase mutating?
   - Current: separate git branch per experiment + .qwenignore perimeter

3. **Parallel experiments**: Sequential only for now (resource constraints)

4. **Git lifecycle strategy**: 
   - Tag pruning: keep best N + last M
   - Alternative: squash after each iteration, keep main clean

5. **Human-in-the-loop**: Not yet implemented (agent has full autonomy)

6. **Real qwen-code integration**: Needs API quota; current Mock agent writes hparams.json, reads it back
