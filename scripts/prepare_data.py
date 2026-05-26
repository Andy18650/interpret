from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert whitespace-separated token ids into uint16 train/val bins.")
    parser.add_argument("--input", required=True, help="Text file containing integer token ids.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-fraction", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = Path(args.input).read_text(encoding="utf-8")
    tokens = np.fromiter((int(x) for x in text.split()), dtype=np.uint16)
    split = max(1, int(len(tokens) * (1.0 - args.val_fraction)))
    tokens[:split].tofile(output_dir / "train.bin")
    tokens[split:].tofile(output_dir / "val.bin")
    print(f"wrote {split:,} train tokens and {len(tokens) - split:,} val tokens")


if __name__ == "__main__":
    main()
