from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OnlineDMCStats:
    total_tokens: int
    stored_tokens: int
    compression_ratio: float


class OnlineDMCState:
    """A minimal CPU-first online cache abstraction for DMC-style merging.

    This is intentionally simple. It exists so the repository has a decode-oriented
    cache object even though the current generation path still uses full-prefix
    rescoring for simplicity.
    """

    def __init__(self, *, batch_size: int, num_heads: int, head_dim: int, init_val: float = 5.0) -> None:
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.init_val = init_val
        self.reset()

    def reset(self) -> None:
        self._keys: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.batch_size)
        ]
        self._values: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.batch_size)
        ]
        self._weights: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.batch_size)
        ]
        self.total_tokens = 0

    def append(self, query_t: torch.Tensor, key_t: torch.Tensor, value_t: torch.Tensor) -> None:
        """Append or merge one decode step.

        Shapes:
        - query_t: [B, H, D]
        - key_t: [B, H, D]
        - value_t: [B, H, D]
        """

        if query_t.shape != key_t.shape or key_t.shape != value_t.shape:
            raise ValueError("query_t, key_t, and value_t must have the same shape")

        batch_size, num_heads, head_dim = key_t.shape
        if (batch_size, num_heads, head_dim) != (self.batch_size, self.num_heads, self.head_dim):
            raise ValueError("Input shape does not match cache configuration")

        router_probs = torch.sigmoid(key_t[..., -1] - self.init_val)
        weights = torch.sigmoid(query_t[..., -1] + self.init_val).clamp_min(1e-6)
        decisions = (router_probs > 0.5).to(key_t.dtype)

        for batch_idx in range(batch_size):
            for head_idx in range(num_heads):
                key_vec = key_t[batch_idx, head_idx].detach().clone()
                value_vec = value_t[batch_idx, head_idx].detach().clone()
                weight = weights[batch_idx, head_idx].detach().clone()

                can_merge = (
                    decisions[batch_idx, head_idx].item() > 0.5
                    and len(self._keys[batch_idx][head_idx]) > 0
                )
                if can_merge:
                    prev_weight = self._weights[batch_idx][head_idx][-1]
                    total_weight = prev_weight + weight
                    self._keys[batch_idx][head_idx][-1] = (
                        self._keys[batch_idx][head_idx][-1] * prev_weight + key_vec * weight
                    ) / total_weight
                    self._values[batch_idx][head_idx][-1] = (
                        self._values[batch_idx][head_idx][-1] * prev_weight + value_vec * weight
                    ) / total_weight
                    self._weights[batch_idx][head_idx][-1] = total_weight
                else:
                    self._keys[batch_idx][head_idx].append(key_vec)
                    self._values[batch_idx][head_idx].append(value_vec)
                    self._weights[batch_idx][head_idx].append(weight)

        self.total_tokens += 1

    def stats(self) -> OnlineDMCStats:
        stored_tokens = sum(
            len(self._keys[batch_idx][head_idx])
            for batch_idx in range(self.batch_size)
            for head_idx in range(self.num_heads)
        )
        if stored_tokens == 0:
            compression_ratio = 1.0
        else:
            compression_ratio = (self.total_tokens * self.batch_size * self.num_heads) / stored_tokens
        return OnlineDMCStats(
            total_tokens=self.total_tokens,
            stored_tokens=stored_tokens,
            compression_ratio=float(compression_ratio),
        )
