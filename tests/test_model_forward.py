import torch

from interpret.config import ModelConfig
from interpret.model import TransformerLM


def make_config(attention_type: str) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        seq_len=16,
        dropout=0.0,
        attention_type=attention_type,
    )


def test_model_forward_backward_standard() -> None:
    model = TransformerLM(make_config("standard"))
    x = torch.randint(0, 128, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 128)
    assert loss is not None
    loss.backward()


def test_model_forward_backward_raw_q_full_k() -> None:
    model = TransformerLM(make_config("raw_q_full_k"))
    x = torch.randint(0, 128, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 128)
    assert loss is not None
    loss.backward()
