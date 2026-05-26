# Data Directory

Training configs expect local token files here:

- `train.bin`
- `val.bin`

These files are intentionally ignored by git because real datasets are large.

Prepare a Hugging Face dataset with:

```bash
python scripts/prepare_data.py --dataset Salesforce/wikitext --dataset-config wikitext-103-raw-v1 --output-dir data
```

Prepare raw text with:

```bash
python scripts/prepare_data.py --input path/to/corpus.txt --format text --output-dir data
```

Prepare pre-tokenized whitespace-separated integer ids with:

```bash
python scripts/prepare_data.py --input path/to/token_ids.txt --format token_ids --output-dir data
```
