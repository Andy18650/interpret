from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistState:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed() -> DistState:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    enabled = world_size > 1
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if enabled and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return DistState(enabled, rank, local_rank, world_size, device)


def barrier(state: DistState) -> None:
    if state.enabled:
        dist.barrier()


def cleanup_distributed(state: DistState) -> None:
    if state.enabled and dist.is_initialized():
        dist.destroy_process_group()
