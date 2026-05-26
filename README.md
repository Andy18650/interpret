# Interpret

Research code for testing whether scaling parameters inside Transformer attention blocks improves generalization or merely removes useful low-rank regularization.

The main comparison is:

- `standard`: normal projected Q/K/V attention.
- `raw_q_full_k`: raw normalized residual stream is used as Q, while each head learns a full-width K projection.

Training length is controlled by `train.train_tokens`; steps are derived from the configured global batch tokens.

## Setup

```bash
source .venv/bin/activate
pip install -e '.[dev]'
```

## Smoke Test

```bash
python scripts/train.py --config configs/smoke.yaml
python scripts/train.py --config configs/smoke_raw_q_full_k.yaml
```

## 8-GPU Training

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/baseline_1b.yaml
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/raw_q_full_k_1b.yaml
```

Set `WANDB_MODE=offline` or `WANDB_DISABLED=true` if online logging is not desired.
