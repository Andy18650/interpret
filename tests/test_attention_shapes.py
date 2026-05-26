import torch

from interpret.attention import RawQFullKAttention, StandardAttention
from interpret.config import ModelConfig
from interpret.rope import precompute_rope_frequencies


def make_config(attention_type: str) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        seq_len=16,
        dropout=0.0,
        attention_type=attention_type,
    )


def test_standard_attention_shape() -> None:
    config = make_config("standard")
    attn = StandardAttention(config)
    x = torch.randn(2, 16, 32)
    cos, sin = precompute_rope_frequencies(8, 16)
    y = attn(x, cos, sin)
    assert y.shape == x.shape


def test_raw_q_full_k_attention_shape() -> None:
    config = make_config("raw_q_full_k")
    attn = RawQFullKAttention(config)
    x = torch.randn(2, 16, 32)
    cos, sin = precompute_rope_frequencies(32, 16)
    y = attn(x, cos, sin)
    assert y.shape == x.shape
