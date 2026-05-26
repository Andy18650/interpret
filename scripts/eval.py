from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from interpret.config import load_config
from interpret.data import build_batchers
from interpret.model import TransformerLM
from train import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_batcher = build_batchers(config.data, config.model, config.train, device, config.run.seed)
    model = TransformerLM(config.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    loss = evaluate(model, val_batcher, args.steps, device, config.train.precision)
    print(f"val_loss: {loss:.4f}" if loss is not None else "no validation data configured")


if __name__ == "__main__":
    main()
