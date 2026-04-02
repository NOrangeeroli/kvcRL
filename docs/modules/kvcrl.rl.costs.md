# `kvcrl.rl.costs`

## Purpose

This module contains the smallest cost and dual-update logic needed for compression-aware RL.

## Main Functions

- `compression_cost_from_decision_rate(decision_rate)`
- `update_dual_lambda(curr_lambda, avg_cost, budget, dual_lr)`

## Cost Definition

The current compression cost is:

- `1 - decision_rate`

This is a simple proxy:

- higher merge/decision rate means more compression,
- lower cost means the compressor is doing more work.

It is deliberately minimal so the RL loop stays easy to inspect.

## Dual Update

`update_dual_lambda(...)` performs a projected ascent step:

- if average cost is above the budget, `lambda` increases,
- if average cost is below the budget, `lambda` decreases,
- the result is clamped to be non-negative.

## Future Direction

This module is the right place to replace the proxy cost with:

- bytes per token,
- peak cache occupancy,
- measured latency,
- or another systems-grounded compression signal.
