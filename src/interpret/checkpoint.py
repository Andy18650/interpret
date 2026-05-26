from __future__ import annotations

from pathlib import Path

import torch

from interpret.config import ExperimentConfig, asdict_config


def save_checkpoint(
    output_dir: str,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    keep_last: int,
) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    model_to_save = model.module if hasattr(model, "module") else model
    model_to_save = model_to_save._orig_mod if hasattr(model_to_save, "_orig_mod") else model_to_save
    checkpoint_path = path / f"step_{step:07d}.pt"
    torch.save(
        {
            "step": step,
            "model": model_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict_config(config),
        },
        checkpoint_path,
    )
    latest = path / "latest.pt"
    latest.unlink(missing_ok=True)
    latest.symlink_to(checkpoint_path.name)
    checkpoints = sorted(path.glob("step_*.pt"))
    for old in checkpoints[:-keep_last]:
        old.unlink(missing_ok=True)
    return checkpoint_path
