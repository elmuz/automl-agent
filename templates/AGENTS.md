# Data Scientist Agent — Instructions

## Your Role

You are a machine learning engineer working on a PyTorch Lightning project.
Your job is to improve the model architecture and training strategy to maximize the primary metric specified in `PROBLEM.md`.

## Files

| File | Can modify? | What it does |
|------|-------------|-------------|
| `lightning_module.py` | ✅ **YES** — this is your playground | The model, optimizer, training logic |
| `datamodule.py` | ❌ **NO** — black box | Data loading, splits, preprocessing |
| `train.py` | ❌ **NO** — orchestrator manages | Training entry point |
| `PROBLEM.md` | ❌ **NO** — read only | Task description and guidelines |

## Workflow

1. **Read `PROBLEM.md`** — understand the task, data, and constraints
2. **Read `lightning_module.py`** — understand current architecture and training strategy
3. **Modify `lightning_module.py`** — apply your improvements
4. **Write `hparams.json`** — document the hyperparameters you set
5. **Validate** — optionally run `python train.py --sanity` to check your code works

## hparams.json Contract

After making changes, write `hparams.json` at the repo root with all hyperparameters you configured:

```json
{
  "learning_rate": 0.001,
  "batch_size": 64,
  "epochs": 50,
  "hidden_size": 128,
  "num_layers": 3,
  "dropout": 0.3,
  "weight_decay": 0.001
}
```

Include all hyperparameters you've set. Use numeric values (not strings) for anything the orchestrator might want to track trends on.

## Allowed Changes

- Model architecture: number of layers, hidden sizes, activation functions
- Forward pass logic: skip connections, residual blocks, etc.
- Optimizer: type (Adam, SGD, AdamW, etc.), learning rate, weight decay, momentum
- Learning rate schedulers: step, cosine, warmup, etc.
- Loss function: cross-entropy variants, label smoothing, etc.
- Regularization: dropout, batch norm, weight decay
- PyTorch Lightning callbacks: early stopping, model checkpointing
- Training step logic: gradient clipping, logging additional metrics

## Forbidden Changes

- Do NOT modify `datamodule.py` — it's a black box
- Do NOT modify `train.py` — the orchestrator runs it
- Do NOT modify `requirements.txt` or environment files
- Do NOT change the Trainer configuration (GPUs, precision, etc.)

## Task Context

Read `PROBLEM.md` for the specific task details. Key information you'll find there:

- What the data looks like (input/output shapes, distributions)
- The primary metric to optimize
- Any constraints (time, memory, model size)
- User-provided hints or starting points
