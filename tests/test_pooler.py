import torch

from kvcrl.dmc.pooler import DynamicPooler


def test_dynamic_pooler_shapes_and_metrics() -> None:
    pooler = DynamicPooler(init_val=5.0, window_size=4, temperature=0.0)
    pooler.eval()

    q = torch.randn(2, 6, 3, 8)
    k = torch.randn(2, 6, 3, 8)
    v = torch.randn(2, 6, 3, 8)
    pooled_k, pooled_v, bias, stats = pooler(q, k, v, router_scale=1.0, target_compression_ratio=2.0)

    assert pooled_k.shape == k.shape
    assert pooled_v.shape == v.shape
    assert bias.shape == (2, 3, 6, 6)
    assert 0.0 <= stats.decision_rate.item() <= 1.0
    assert stats.realized_cr.item() >= 1.0
