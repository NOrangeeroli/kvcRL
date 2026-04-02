import torch

from kvcrl.config import ModelConfig
from kvcrl.models.tiny_lm import TinyCausalLM


def test_tiny_lm_forward_and_generate() -> None:
    model = TinyCausalLM(ModelConfig(max_seq_len=32, d_model=64, d_ff=128, n_heads=4, n_layers=2))
    x = torch.randint(0, 259, (2, 12))
    y = torch.randint(0, 259, (2, 12))

    out = model(x, labels=y, router_scale=1.0, target_compression_ratio=2.0)
    assert out.logits.shape == (2, 12, 259)
    assert out.metrics.lm_loss is not None
    assert out.metrics.realized_cr.item() >= 1.0

    generated, stats = model.generate(x[:, :4], max_new_tokens=3, greedy=True)
    assert generated.shape == (2, 7)
    assert stats["realized_cr"] >= 1.0
