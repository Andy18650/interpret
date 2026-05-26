import torch

from interpret.rope import apply_rope, precompute_rope_frequencies


def test_rope_preserves_shape_and_norm() -> None:
    x = torch.randn(2, 4, 8, 16)
    cos, sin = precompute_rope_frequencies(16, 8)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-5)
