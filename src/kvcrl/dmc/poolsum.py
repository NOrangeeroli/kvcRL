from __future__ import annotations

import torch
import torch.nn.functional as F


def poolsum(
    x: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    window_size: int = 12,
) -> torch.Tensor:
    """Windowed continuous pooling for CPU-first DMC experiments.

    Shapes:
    - x: [B, T, D]
    - boundaries: [B, T - 1], values in [0, 1]
    - weights: [B, T] or None
    """

    if x.ndim != 3:
        raise ValueError(f"Expected x to have shape [B, T, D], got {tuple(x.shape)}")
    if boundaries.ndim != 2:
        raise ValueError(
            f"Expected boundaries to have shape [B, T - 1], got {tuple(boundaries.shape)}"
        )
    if x.size(1) - 1 != boundaries.size(1):
        raise ValueError("Boundary length must be one less than sequence length")

    x = x.float()
    boundaries = boundaries.float()
    weights = weights.float() if weights is not None else None

    batch_size, seq_len, dim = x.shape
    output = torch.zeros_like(x)

    for b in range(batch_size):
        for t in range(seq_len):
            start = max(0, t - window_size + 1)
            coeff = 1.0
            numerator = torch.zeros(dim, device=x.device, dtype=x.dtype)
            denominator = 0.0

            for idx in range(t, start - 1, -1):
                token_weight = 1.0 if weights is None else float(weights[b, idx].item())
                numerator = numerator + x[b, idx] * coeff * token_weight
                denominator += coeff * token_weight
                if idx > start:
                    coeff *= float(boundaries[b, idx - 1].item())

            output[b, t] = numerator / max(denominator, 1e-6)

    return output


def causal_additive_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    return torch.triu(mask, diagonal=1)


def expand_token_mask(token_mask: torch.Tensor) -> torch.Tensor:
    """Convert [B, T, H] token penalties into [B, H, T, T] additive attention bias."""
    batch_size, seq_len, heads = token_mask.shape
    bias = token_mask.permute(0, 2, 1)[:, :, None, :].expand(batch_size, heads, seq_len, seq_len).clone()
    diag = torch.arange(seq_len, device=token_mask.device)
    bias[:, :, diag, diag] = 0.0
    bias = bias + causal_additive_mask(seq_len, token_mask.device)[None, None, :, :]
    return bias
