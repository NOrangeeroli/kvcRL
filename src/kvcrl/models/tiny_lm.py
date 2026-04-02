from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvcrl.config import ModelConfig
from kvcrl.dmc.pooler import DMCPoolerStats, DynamicPooler


@dataclass
class LayerMetrics:
    decision_rate: float
    realized_cr: float


@dataclass
class ModelMetrics:
    lm_loss: torch.Tensor | None
    dmc_aux_loss: torch.Tensor
    decision_rate: torch.Tensor
    realized_cr: torch.Tensor
    layer_metrics: list[LayerMetrics]


@dataclass
class LMOutput:
    logits: torch.Tensor
    metrics: ModelMetrics


class DMCMultiheadSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.o_proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.pooler = DynamicPooler(
            init_val=config.dmc_init_val,
            window_size=config.dmc_window_size,
            temperature=config.dmc_temp,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        router_scale: float,
        target_compression_ratio: float | None,
    ) -> tuple[torch.Tensor, DMCPoolerStats]:
        batch_size, seq_len, hidden_dim = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)

        k, v, bias, stats = self.pooler(
            q,
            k,
            v,
            router_scale=router_scale,
            target_compression_ratio=target_compression_ratio,
        )

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim**0.5)
        attn_scores = attn_scores + bias
        attn = F.softmax(attn_scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, hidden_dim)
        out = self.o_proj(out)
        return out, stats


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = DMCMultiheadSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        router_scale: float,
        target_compression_ratio: float | None,
    ) -> tuple[torch.Tensor, DMCPoolerStats]:
        attn_out, stats = self.attn(
            self.ln1(x),
            router_scale=router_scale,
            target_compression_ratio=target_compression_ratio,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, stats


class TinyCausalLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        router_scale: float = 1.0,
        target_compression_ratio: float | None = None,
    ) -> LMOutput:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")

        positions = torch.arange(seq_len, device=input_ids.device)[None, :]
        x = self.tok_emb(input_ids) + self.pos_emb(positions)

        stats_per_layer: list[DMCPoolerStats] = []
        for block in self.blocks:
            x, stats = block(
                x,
                router_scale=router_scale,
                target_compression_ratio=target_compression_ratio,
            )
            stats_per_layer.append(stats)

        logits = self.lm_head(self.ln_f(x))

        lm_loss = None
        if labels is not None:
            lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        dmc_aux_loss = torch.stack([stats.auxiliary_loss for stats in stats_per_layer]).mean()
        decision_rate = torch.stack([stats.decision_rate for stats in stats_per_layer]).mean()
        realized_cr = torch.stack([stats.realized_cr for stats in stats_per_layer]).mean()
        metrics = ModelMetrics(
            lm_loss=lm_loss,
            dmc_aux_loss=dmc_aux_loss,
            decision_rate=decision_rate,
            realized_cr=realized_cr,
            layer_metrics=[
                LayerMetrics(
                    decision_rate=float(stats.decision_rate.detach().item()),
                    realized_cr=float(stats.realized_cr.detach().item()),
                )
                for stats in stats_per_layer
            ],
        )
        return LMOutput(logits=logits, metrics=metrics)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        greedy: bool = False,
        router_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        generated = input_ids
        running_decision_rates: list[float] = []
        running_crs: list[float] = []

        for _ in range(max_new_tokens):
            out = self(
                generated[:, -self.config.max_seq_len :],
                router_scale=router_scale,
                target_compression_ratio=None,
            )
            logits = out.logits[:, -1, :]
            running_decision_rates.append(float(out.metrics.decision_rate.item()))
            running_crs.append(float(out.metrics.realized_cr.item()))

            if greedy or temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)

        stats = {
            "decision_rate": sum(running_decision_rates) / max(len(running_decision_rates), 1),
            "realized_cr": sum(running_crs) / max(len(running_crs), 1),
        }
        return generated, stats
