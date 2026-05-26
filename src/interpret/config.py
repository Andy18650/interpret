from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunConfig:
    name: str
    output_dir: str
    seed: int
    wandb_project: str
    wandb_mode: str = "online"


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    seq_len: int
    dropout: float
    attention_type: str


@dataclass(frozen=True)
class DataConfig:
    train_bin: str | None
    val_bin: str | None
    synthetic: bool = False


@dataclass(frozen=True)
class TrainConfig:
    train_tokens: int
    global_batch_tokens: int
    micro_batch_size: int
    learning_rate: float
    min_learning_rate: float
    warmup_tokens: int
    weight_decay: float
    grad_clip: float
    val_interval_steps: int
    val_steps: int
    checkpoint_interval_steps: int
    keep_last_checkpoints: int
    compile: bool
    precision: str


@dataclass(frozen=True)
class ExperimentConfig:
    run: RunConfig
    model: ModelConfig
    data: DataConfig
    train: TrainConfig


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return ExperimentConfig(
        run=RunConfig(**raw["run"]),
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw["data"]),
        train=TrainConfig(**raw["train"]),
    )


def asdict_config(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "run": config.run.__dict__,
        "model": config.model.__dict__,
        "data": config.data.__dict__,
        "train": config.train.__dict__,
    }
