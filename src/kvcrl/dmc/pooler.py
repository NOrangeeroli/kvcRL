from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvcrl.dmc.poolsum import expand_token_mask, poolsum

MASK_CONST = -50_000.0


@dataclass
class DMCPoolerStats:
    decision_rate: torch.Tensor
    router_prob_mean: torch.Tensor
    realized_cr: torch.Tensor
    auxiliary_loss: torch.Tensor


def straight_through_decisions(probs: torch.Tensor) -> torch.Tensor:
    hard = (probs > 0.5).to(probs.dtype)
    return hard - probs.detach() + probs


class DynamicPooler(nn.Module):
    def __init__(self, *, init_val: float, window_size: int, temperature: float) -> None:
        super().__init__()
        self.init_val = init_val
        self.window_size = window_size
        self.temperature = temperature

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        router_scale: float = 1.0,
        target_compression_ratio: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DMCPoolerStats]:
        """Apply DMC-style compression on full-sequence K/V.

        Expects [B, T, H, D].
        """

        batch_size, seq_len, heads, head_dim = keys.shape
        merged_keys = keys.reshape(batch_size * heads, seq_len, head_dim)
        merged_values = values.reshape(batch_size * heads, seq_len, head_dim)

        router_logits = router_scale * (keys[..., -1] - self.init_val)
        router_logits_flat = router_logits.permute(0, 2, 1).reshape(batch_size * heads, seq_len)

        if self.training:
            router_probs = torch.sigmoid(self._add_noise(router_logits_flat))
        else:
            router_probs = straight_through_decisions(torch.sigmoid(router_logits_flat))

        weight_logits = router_scale * queries[..., -1]
        weights = torch.sigmoid(weight_logits + self.init_val).permute(0, 2, 1).reshape(batch_size * heads, seq_len)
        weights = weights + torch.finfo(queries.dtype).eps

        pooled = poolsum(
            torch.cat([merged_keys, merged_values], dim=-1),
            router_probs[:, 1:],
            weights=weights,
            window_size=self.window_size,
        )
        pooled_keys = pooled[:, :, :head_dim].reshape(batch_size, heads, seq_len, head_dim).permute(0, 2, 1, 3)
        pooled_values = pooled[:, :, head_dim:].reshape(batch_size, heads, seq_len, head_dim).permute(0, 2, 1, 3)

        router_probs_reshaped = router_probs.reshape(batch_size, heads, seq_len).permute(0, 2, 1)
        token_bias = self._token_bias(router_logits, router_probs_reshaped)

        decisions = straight_through_decisions(router_probs_reshaped)
        decision_rate = decisions.mean()
        realized_cr = 1.0 / torch.clamp(1.0 - decision_rate, min=1e-6)

        target_prior = 0.0
        if target_compression_ratio is not None:
            target_prior = 1.0 - (1.0 / target_compression_ratio)
        aux_loss = torch.clamp(target_prior - decisions.mean(dim=(0, 2)), min=0.0).mean()

        stats = DMCPoolerStats(
            decision_rate=decision_rate,
            router_prob_mean=router_probs_reshaped.mean(),
            realized_cr=realized_cr,
            auxiliary_loss=aux_loss,
        )
        return pooled_keys, pooled_values, token_bias, stats

    def _token_bias(self, router_logits: torch.Tensor, router_probs: torch.Tensor) -> torch.Tensor:
        if self.training:
            token_penalty = F.logsigmoid(-router_logits)
        else:
            token_penalty = router_probs * MASK_CONST
        return expand_token_mask(token_penalty)

    def _add_noise(self, logits: torch.Tensor) -> torch.Tensor:
        if self.temperature <= 0:
            return logits
        g1 = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-6)))
        g2 = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-6)))
        return (logits + g1 - g2) / self.temperature
