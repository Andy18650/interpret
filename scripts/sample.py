from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from interpret.config import load_config
from interpret.model import TransformerLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True, help="Whitespace-separated token ids.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerLM(config.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    ids = [int(x) for x in args.prompt.split()]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(args.max_new_tokens):
        x_cond = x[:, -config.model.seq_len :]
        logits, _ = model(x_cond)
        logits = logits[:, -1, :] / args.temperature
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        x = torch.cat([x, next_id], dim=1)
    print(" ".join(str(i) for i in x[0].tolist()))


if __name__ == "__main__":
    main()
