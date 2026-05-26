from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from interpret.checkpoint import save_checkpoint
from interpret.config import asdict_config, load_config
from interpret.data import build_batchers, gradient_accumulation_steps
from interpret.distributed import barrier, cleanup_distributed, init_distributed
from interpret.metrics import mean_across_ranks
from interpret.model import TransformerLM, estimate_training_flops
from interpret.optim import build_optimizer, learning_rate_for_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda":
        return contextlib.nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model: torch.nn.Module, batcher, steps: int, device: torch.device, precision: str) -> float | None:
    if batcher is None or steps <= 0:
        return None
    model.eval()
    losses = []
    for _ in range(steps):
        x, y = batcher.next_batch()
        with autocast_context(device, precision):
            _, loss = model(x, y)
        assert loss is not None
        losses.append(mean_across_ranks(loss.detach()))
    model.train()
    return torch.stack(losses).mean().item()


def maybe_init_wandb(config, enabled: bool):
    if not enabled or config.run.wandb_mode == "disabled" or os.environ.get("WANDB_DISABLED") == "true":
        return None
    import wandb
    import swanlab
    swanlab.sync_wandb()

    return wandb.init(
        project=config.run.wandb_project,
        name=config.run.name,
        mode=config.run.wandb_mode,
        config=asdict_config(config),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dist_state = init_distributed()
    torch.manual_seed(config.run.seed + dist_state.rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_batcher, val_batcher = build_batchers(
        config.data,
        config.model,
        config.train,
        dist_state.device,
        config.run.seed + 1000 * dist_state.rank,
    )
    accum_steps = gradient_accumulation_steps(config.train, config.model, dist_state.world_size)
    max_steps = math.ceil(config.train.train_tokens / config.train.global_batch_tokens)

    raw_model = TransformerLM(config.model).to(dist_state.device)
    model = raw_model
    if config.train.compile:
        model = torch.compile(model)
    if dist_state.enabled:
        model = DistributedDataParallel(model, device_ids=[dist_state.local_rank] if dist_state.device.type == "cuda" else None)
    optimizer = build_optimizer(model, config.train)
    wandb_run = maybe_init_wandb(config, dist_state.is_main)

    if dist_state.is_main:
        params = raw_model.parameter_count()
        print(f"parameters: {params:,}")
        print(f"train_tokens: {config.train.train_tokens:,}")
        print(f"global_batch_tokens: {config.train.global_batch_tokens:,}")
        print(f"max_steps: {max_steps:,}")
        print(f"grad_accum_steps: {accum_steps:,}")
        print(f"estimated_training_flops: {estimate_training_flops(params, config.train.train_tokens):.3e}")

    start_time = time.time()
    iterator = range(max_steps)
    if dist_state.is_main:
        iterator = tqdm(iterator, desc="training")
    for step in iterator:
        lr = learning_rate_for_step(step, config.train)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for micro_step in range(accum_steps):
            x, y = train_batcher.next_batch()
            sync_context = contextlib.nullcontext()
            if dist_state.enabled and micro_step < accum_steps - 1:
                sync_context = model.no_sync()
            with sync_context:
                with autocast_context(dist_state.device, config.train.precision):
                    _, loss = model(x, y)
                assert loss is not None
                loss = loss / accum_steps
                loss.backward()
                total_loss += loss.detach().item()
        if config.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
        optimizer.step()

        train_loss = mean_across_ranks(torch.tensor(total_loss, device=dist_state.device)).item()
        tokens_seen = min((step + 1) * config.train.global_batch_tokens, config.train.train_tokens)
        log = {"train/loss": train_loss, "train/lr": lr, "train/tokens": tokens_seen, "train/step": step + 1}

        if (step + 1) % config.train.val_interval_steps == 0 or step + 1 == max_steps:
            val_loss = evaluate(model, val_batcher, config.train.val_steps, dist_state.device, config.train.precision)
            if val_loss is not None:
                log["val/loss"] = val_loss
        if dist_state.is_main and wandb_run is not None:
            wandb_run.log(log, step=step + 1)
        if dist_state.is_main and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{train_loss:.3f}", lr=f"{lr:.2e}")

        should_checkpoint = (step + 1) % config.train.checkpoint_interval_steps == 0 or step + 1 == max_steps
        if should_checkpoint:
            barrier(dist_state)
            if dist_state.is_main:
                save_checkpoint(
                    config.run.output_dir,
                    step + 1,
                    model,
                    optimizer,
                    config,
                    config.train.keep_last_checkpoints,
                )
            barrier(dist_state)

    if dist_state.is_main:
        elapsed = time.time() - start_time
        print(f"finished in {elapsed:.1f}s")
        if wandb_run is not None:
            wandb_run.finish()
    cleanup_distributed(dist_state)


if __name__ == "__main__":
    main()
