# `kvcrl.dmc.pooler`

## Purpose

This module implements the main DMC-style learnable compressor used during full-sequence training.

## Main Types

- `DMCPoolerStats`
- `DynamicPooler`

## Routing Logic

The implementation uses the last feature dimension as a lightweight control channel:

- K produces router logits that decide whether to append or merge.
- Q produces merge weights that control the weighted average.

The flow inside `DynamicPooler.forward(...)` is:

1. Compute routing logits from keys.
2. Convert logits to routing probabilities.
3. Add Gumbel-style noise during training.
4. Compute merge weights from queries.
5. Call `poolsum(...)` on concatenated K/V.
6. Build an additive attention bias so merged tokens are masked correctly.
7. Compute realized compression statistics.
8. Compute an auxiliary loss toward the target compression ratio.

## Important Functions

- `straight_through_decisions(...)`: creates hard decisions with a straight-through estimator.
- `DynamicPooler._token_bias(...)`: converts routing outputs into additive attention penalties.
- `DynamicPooler._add_noise(...)`: injects stochasticity into router logits during training.

## Outputs

The forward pass returns:

- pooled keys,
- pooled values,
- additive attention bias,
- `DMCPoolerStats`.

`DMCPoolerStats` contains:

- `decision_rate`,
- `router_prob_mean`,
- `realized_cr`,
- `auxiliary_loss`.

## Research Meaning

This module is where the code turns “learnable KV compression” into a differentiable training-time object. It is the main module you would replace or extend when comparing DMC against another learnable KV compressor.
