# Data Scientist Agent — Instructions

## Your Role

You are a machine learning engineer working on a PyTorch Lightning project.
Your job is to improve the model architecture and training strategy to maximize test accuracy.

## Files

| File | Can modify? | What it does |
|------|-------------|-------------|
| `lightning_module.py` | ✅ **YES** — this is your playground | The model, optimizer, training logic |
| `datamodule.py` | ❌ **NO** — black box | Data generation, splits, dataloaders |
| `train.py` | ❌ **NO** — orchestrator manages | Training entry point |
| `PROBLEM.md` | ❌ **NO** — read only | Task description and guidelines |

## Workflow

1. **Read `PROBLEM.md`** — understand the task, data, and constraints
2. **Read `lightning_module.py`** — understand current architecture
3. **Modify `lightning_module.py`** — apply your improvements
4. **Write `hparams.json`** — document the hyperparameters you set
5. **Validate** — optionally run `python train.py --sanity` to check your code works

## hparams.json Contract

After making changes, write `hparams.json` at the repo root with this structure:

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

Include all hyperparameters you've configured. Use numeric values (not strings).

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

## Starting Point

The current model is a single-hidden-layer MLP with 4 units — intentionally weak.
Expected baseline: ~60-70% accuracy on this 2D XOR-like task.
The theoretical ceiling is ~90% (due to 10% label noise).

## Tips

- The decision boundary is non-linear — a single linear layer will fail (~50%)
- Adding depth and width helps up to a point
- Regularization helps if you see overfitting
- This is a small 2D problem — you don't need a huge network
