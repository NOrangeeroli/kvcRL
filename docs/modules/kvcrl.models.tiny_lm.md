# `kvcrl.models.tiny_lm`

## Purpose

This module defines the tiny decoder-only language model used throughout the repository.

## Main Types

- `LayerMetrics`
- `ModelMetrics`
- `LMOutput`
- `DMCMultiheadSelfAttention`
- `TransformerBlock`
- `TinyCausalLM`

## Model Structure

`TinyCausalLM` contains:

- token embedding,
- position embedding,
- a stack of transformer blocks,
- final layer norm,
- output projection.

Each `TransformerBlock` contains:

- pre-norm self-attention,
- DMC-enabled multi-head self-attention,
- MLP,
- residual connections.

## DMC Integration

`DMCMultiheadSelfAttention`:

- projects Q/K/V,
- passes them through `DynamicPooler`,
- receives pooled K/V plus an additive bias,
- runs causal self-attention on the compressed representations.

So DMC is not a sidecar metric here. It is part of the forward pass.

## Outputs

The forward pass returns `LMOutput`, which contains:

- `logits`,
- `ModelMetrics`.

`ModelMetrics` aggregates:

- language-model loss,
- DMC auxiliary loss,
- mean decision rate,
- mean realized compression ratio,
- per-layer metrics.

## Generation

`generate(...)` performs autoregressive decoding by repeatedly:

1. feeding the current prefix through the model,
2. taking the final-token logits,
3. sampling or greedy decoding the next token,
4. appending that token to the prefix.

This is simple and correct for local development, but it does not yet use the online cache abstraction.
