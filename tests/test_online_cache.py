import torch

from kvcrl.dmc.cache import OnlineDMCState


def test_online_dmc_state_tracks_compression() -> None:
    state = OnlineDMCState(batch_size=1, num_heads=1, head_dim=4, init_val=-10.0)
    q = torch.zeros(1, 1, 4)
    k = torch.zeros(1, 1, 4)
    v = torch.zeros(1, 1, 4)

    state.append(q, k, v)
    state.append(q, k, v)

    stats = state.stats()
    assert stats.total_tokens == 2
    assert stats.stored_tokens == 1
    assert stats.compression_ratio >= 2.0
