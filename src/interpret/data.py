from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from interpret.config import DataConfig, ModelConfig, TrainConfig


class TokenBatcher:
    def __init__(
        self,
        tokens: np.ndarray | None,
        config: ModelConfig,
        micro_batch_size: int,
        device: torch.device,
        seed: int,
        synthetic: bool,
    ) -> None:
        self.tokens = tokens
        self.config = config
        self.micro_batch_size = micro_batch_size
        self.device = device
        self.synthetic = synthetic
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        if not synthetic and tokens is None:
            raise ValueError("tokens are required when synthetic=false")
        if tokens is not None and len(tokens) <= config.seq_len + 1:
            raise ValueError("token file is too small for configured seq_len")

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.synthetic:
            data = torch.randint(
                low=0,
                high=self.config.vocab_size,
                size=(self.micro_batch_size, self.config.seq_len + 1),
                generator=self.generator,
                dtype=torch.long,
            )
        else:
            assert self.tokens is not None
            starts = torch.randint(
                low=0,
                high=len(self.tokens) - self.config.seq_len - 1,
                size=(self.micro_batch_size,),
                generator=self.generator,
            ).tolist()
            data = torch.stack(
                [torch.from_numpy(self.tokens[i : i + self.config.seq_len + 1].astype(np.int64)) for i in starts]
            )
        data = data.to(self.device, non_blocking=True)
        return data[:, :-1], data[:, 1:]


def load_tokens(path: str | None) -> np.ndarray | None:
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"token file not found: {file_path}. Prepare data with "
            "`python scripts/prepare_data.py --input path/to/corpus.txt --format text --output-dir data`, "
            "or use a synthetic smoke config."
        )
    return np.memmap(file_path, dtype=np.uint16, mode="r")


def build_batchers(
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    device: torch.device,
    seed: int,
) -> tuple[TokenBatcher, TokenBatcher | None]:
    train_tokens = load_tokens(data_config.train_bin)
    val_tokens = load_tokens(data_config.val_bin)
    train = TokenBatcher(
        train_tokens,
        model_config,
        train_config.micro_batch_size,
        device,
        seed,
        synthetic=data_config.synthetic,
    )
    val = None
    if data_config.synthetic or val_tokens is not None:
        val = TokenBatcher(
            val_tokens,
            model_config,
            train_config.micro_batch_size,
            device,
            seed + 1,
            synthetic=data_config.synthetic,
        )
    return train, val


def gradient_accumulation_steps(train_config: TrainConfig, model_config: ModelConfig, world_size: int) -> int:
    tokens_per_micro_step = train_config.micro_batch_size * model_config.seq_len * world_size
    if train_config.global_batch_tokens % tokens_per_micro_step != 0:
        raise ValueError("global_batch_tokens must be divisible by micro_batch_size * seq_len * world_size")
    return train_config.global_batch_tokens // tokens_per_micro_step
