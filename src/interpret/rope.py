from __future__ import annotations

import torch


def precompute_rope_frequencies(
    dim: int,
    seq_len: int,
    device: torch.device | None = None,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if dim % 2 != 0:
        raise ValueError("RoPE dimension must be even")
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, seq, dim]
    seq_len = x.size(-2)
    cos = cos[:seq_len].to(dtype=x.dtype, device=x.device)[None, None, :, :]
    sin = sin[:seq_len].to(dtype=x.dtype, device=x.device)[None, None, :, :]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = x_even * cos - x_odd * sin
    rotated[..., 1::2] = x_even * sin + x_odd * cos
    return rotated
