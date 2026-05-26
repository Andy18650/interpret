from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tiktoken


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare uint16 token bins for training.")
    parser.add_argument("--input", required=True, help="Text file containing integer token ids.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-fraction", type=float, default=0.001)
    parser.add_argument(
        "--format",
        choices=("text", "token_ids"),
        default="text",
        help="Use text for raw text corpora, or token_ids for whitespace-separated integer ids.",
    )
    parser.add_argument("--tokenizer", default="gpt2", help="tiktoken tokenizer name used when --format=text.")
    return parser.parse_args()


def tokenize_text(path: Path, tokenizer_name: str) -> np.ndarray:
    enc = tiktoken.get_encoding(tokenizer_name)
    text = path.read_text(encoding="utf-8")
    return np.array(enc.encode_ordinary(text), dtype=np.uint16)


def read_token_ids(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    return np.fromiter((int(x) for x in text.split()), dtype=np.uint16)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input)
    if args.format == "text":
        tokens = tokenize_text(input_path, args.tokenizer)
    else:
        tokens = read_token_ids(input_path)
    if len(tokens) < 2:
        raise ValueError("input produced fewer than two tokens")
    split = max(1, int(len(tokens) * (1.0 - args.val_fraction)))
    split = min(split, len(tokens) - 1)
    tokens[:split].tofile(output_dir / "train.bin")
    tokens[split:].tofile(output_dir / "val.bin")
    print(f"wrote {split:,} train tokens and {len(tokens) - split:,} val tokens")


if __name__ == "__main__":
    main()
