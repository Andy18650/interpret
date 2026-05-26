from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import tiktoken

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import get_dataset_split_names, load_dataset
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare uint16 token bins for training.")
    parser.add_argument("--input", help="Local input file. Required unless --dataset is set.")
    parser.add_argument("--dataset", help="Hugging Face dataset name, for example HuggingFaceFW/fineweb-edu.")
    parser.add_argument("--dataset-config", help="Optional Hugging Face dataset config/subset name.")
    parser.add_argument("--train-split", default="train", help="Hugging Face train split expression.")
    parser.add_argument("--val-split", help="Hugging Face validation split expression. Auto-detected when omitted.")
    parser.add_argument("--text-column", default="text", help="Dataset column containing raw text.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-fraction", type=float, default=0.001)
    parser.add_argument(
        "--format",
        choices=("text", "token_ids"),
        default="text",
        help="Local --input format. Ignored when --dataset is set.",
    )
    parser.add_argument("--tokenizer", default="gpt2", help="tiktoken tokenizer name used when --format=text.")
    parser.add_argument("--max-train-tokens", type=int, help="Optional cap for train tokens.")
    parser.add_argument("--max-val-tokens", type=int, help="Optional cap for validation tokens.")
    parser.add_argument("--no-eos", action="store_true", help="Do not append the tokenizer EOT token after each document.")
    return parser.parse_args()


def tokenize_text(path: Path, tokenizer_name: str) -> np.ndarray:
    enc = tiktoken.get_encoding(tokenizer_name)
    text = path.read_text(encoding="utf-8")
    return np.array(enc.encode_ordinary(text), dtype=np.uint16)


def read_token_ids(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    return np.fromiter((int(x) for x in text.split()), dtype=np.uint16)


def validate_uint16(tokens: list[int] | np.ndarray) -> None:
    if len(tokens) == 0:
        return
    max_token = max(tokens) if isinstance(tokens, list) else int(tokens.max())
    if max_token > np.iinfo(np.uint16).max:
        raise ValueError("token ids exceed uint16 range; choose a smaller-vocabulary tokenizer or change data dtype")


def write_tokens(path: Path, token_iter: Iterable[list[int]], max_tokens: int | None = None) -> int:
    count = 0
    try:
        with path.open("wb") as f:
            for tokens in tqdm(token_iter, desc=f"writing {path.name}"):
                if max_tokens is not None:
                    remaining = max_tokens - count
                    if remaining <= 0:
                        break
                    tokens = tokens[:remaining]
                if not tokens:
                    continue
                validate_uint16(tokens)
                np.asarray(tokens, dtype=np.uint16).tofile(f)
                count += len(tokens)
    finally:
        close = getattr(token_iter, "close", None)
        if close is not None:
            close()
    return count


def hf_split_names(dataset_name: str, dataset_config: str | None) -> list[str]:
    try:
        return get_dataset_split_names(dataset_name, dataset_config)
    except Exception:
        return []


def choose_hf_splits(args: argparse.Namespace) -> tuple[str, str | None]:
    if args.val_split:
        return args.train_split, args.val_split
    split_names = hf_split_names(args.dataset, args.dataset_config)
    for candidate in ("validation", "val", "test"):
        if candidate in split_names:
            return args.train_split, candidate
    return args.train_split, None


def iter_hf_tokens(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    text_column: str,
    tokenizer_name: str,
    add_eos: bool,
) -> Iterable[list[int]]:
    dataset = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    enc = tiktoken.get_encoding(tokenizer_name)
    eos = [enc.eot_token] if add_eos else []
    for row in dataset:
        if text_column not in row:
            columns = ", ".join(row.keys())
            raise KeyError(f"text column {text_column!r} not found; available columns: {columns}")
        text = row[text_column]
        if text is None:
            continue
        if not isinstance(text, str):
            text = str(text)
        yield enc.encode_ordinary(text) + eos


def write_hf_train_val_from_one_split(
    train_path: Path,
    val_path: Path,
    token_iter: Iterable[list[int]],
    val_fraction: float,
    max_train_tokens: int | None,
    max_val_tokens: int | None,
) -> tuple[int, int]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1 when deriving validation from train")
    val_every = max(2, round(1.0 / val_fraction))
    train_count = 0
    val_count = 0
    try:
        with train_path.open("wb") as train_f, val_path.open("wb") as val_f:
            for index, tokens in enumerate(tqdm(token_iter, desc="writing train.bin/val.bin")):
                if not tokens:
                    continue
                write_val = index % val_every == 0
                if write_val and max_val_tokens is not None:
                    write_val = val_count < max_val_tokens
                if not write_val and max_train_tokens is not None:
                    write_val = train_count >= max_train_tokens and (max_val_tokens is None or val_count < max_val_tokens)
                if write_val:
                    if max_val_tokens is not None:
                        tokens = tokens[: max_val_tokens - val_count]
                    target = val_f
                    val_count += len(tokens)
                else:
                    if max_train_tokens is not None:
                        tokens = tokens[: max_train_tokens - train_count]
                    target = train_f
                    train_count += len(tokens)
                if not tokens:
                    continue
                validate_uint16(tokens)
                np.asarray(tokens, dtype=np.uint16).tofile(target)
                train_done = max_train_tokens is not None and train_count >= max_train_tokens
                val_done = max_val_tokens is not None and val_count >= max_val_tokens
                if train_done and val_done:
                    break
    finally:
        close = getattr(token_iter, "close", None)
        if close is not None:
            close()
    return train_count, val_count


def prepare_hf_dataset(args: argparse.Namespace, output_dir: Path) -> None:
    train_split, val_split = choose_hf_splits(args)
    print(f"dataset: {args.dataset}")
    if args.dataset_config:
        print(f"dataset_config: {args.dataset_config}")
    print(f"train_split: {train_split}")
    print(f"val_split: {val_split or f'derived from {train_split}'}")
    add_eos = not args.no_eos
    if val_split is None:
        train_count, val_count = write_hf_train_val_from_one_split(
            output_dir / "train.bin",
            output_dir / "val.bin",
            iter_hf_tokens(args.dataset, args.dataset_config, train_split, args.text_column, args.tokenizer, add_eos),
            args.val_fraction,
            args.max_train_tokens,
            args.max_val_tokens,
        )
    else:
        train_count = write_tokens(
            output_dir / "train.bin",
            iter_hf_tokens(args.dataset, args.dataset_config, train_split, args.text_column, args.tokenizer, add_eos),
            args.max_train_tokens,
        )
        val_count = write_tokens(
            output_dir / "val.bin",
            iter_hf_tokens(args.dataset, args.dataset_config, val_split, args.text_column, args.tokenizer, add_eos),
            args.max_val_tokens,
        )
    print(f"wrote {train_count:,} train tokens and {val_count:,} val tokens")


def prepare_local_file(args: argparse.Namespace, output_dir: Path) -> None:
    if not args.input:
        raise ValueError("--input is required unless --dataset is set")
    input_path = Path(args.input)
    if args.format == "text":
        tokens = tokenize_text(input_path, args.tokenizer)
    else:
        tokens = read_token_ids(input_path)
    if len(tokens) < 2:
        raise ValueError("input produced fewer than two tokens")
    validate_uint16(tokens)
    split = max(1, int(len(tokens) * (1.0 - args.val_fraction)))
    split = min(split, len(tokens) - 1)
    tokens[:split].tofile(output_dir / "train.bin")
    tokens[split:].tofile(output_dir / "val.bin")
    print(f"wrote {split:,} train tokens and {len(tokens) - split:,} val tokens")


def main() -> None:
    args = parse_args()
    if bool(args.input) == bool(args.dataset):
        raise ValueError("set exactly one of --input or --dataset")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset:
        prepare_hf_dataset(args, output_dir)
    else:
        prepare_local_file(args, output_dir)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
