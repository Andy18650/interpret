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

## Prepare Data

The 1B configs expect `data/train.bin` and `data/val.bin`. These files are local artifacts and are not committed.

For a Hugging Face dataset:

```bash
python scripts/prepare_data.py --dataset Salesforce/wikitext --dataset-config wikitext-103-raw-v1 --output-dir data
```

For a larger dataset with token caps while testing:

```bash
python scripts/prepare_data.py --dataset HuggingFaceFW/fineweb-edu --dataset-config sample-10BT --max-train-tokens 100000000 --max-val-tokens 1000000 --output-dir data
```

Datasets with only a `train` split derive validation locally from that streamed split using `--val-fraction`.

For a raw text corpus:

```bash
python scripts/prepare_data.py --input path/to/corpus.txt --format text --output-dir data
```

For whitespace-separated token ids:

```bash
python scripts/prepare_data.py --input path/to/token_ids.txt --format token_ids --output-dir data
```

## 8-GPU Training

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/baseline_1b.yaml
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/raw_q_full_k_1b.yaml
```

Set `WANDB_MODE=offline` or `WANDB_DISABLED=true` if online logging is not desired.
