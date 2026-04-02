import torch

from kvcrl.dmc.poolsum import poolsum


def test_poolsum_identity_when_no_merges() -> None:
    x = torch.tensor([[[1.0], [2.0], [3.0]]])
    boundaries = torch.zeros(1, 2)
    out = poolsum(x, boundaries, window_size=3)
    assert torch.allclose(out, x)


def test_poolsum_merges_previous_tokens() -> None:
    x = torch.tensor([[[1.0], [3.0], [5.0]]])
    boundaries = torch.tensor([[1.0, 1.0]])
    out = poolsum(x, boundaries, window_size=3)
    expected = torch.tensor([[[1.0], [2.0], [3.0]]])
    assert torch.allclose(out, expected)
