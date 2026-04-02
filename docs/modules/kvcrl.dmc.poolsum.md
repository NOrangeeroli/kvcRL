# `kvcrl.dmc.poolsum`

## Purpose

This module contains the low-level pooling math used by the DMC pooler.

## Main Functions

- `poolsum(...)`
- `causal_additive_mask(...)`
- `expand_token_mask(...)`

## `poolsum(...)`

This function performs windowed continuous pooling over a sequence:

- `x` has shape `[B, T, D]`,
- `boundaries` has shape `[B, T - 1]`,
- optional `weights` has shape `[B, T]`.

Conceptually:

- each time step can absorb earlier steps inside a fixed window,
- boundary values control how much earlier content is propagated,
- optional weights change how strongly each token contributes.

The implementation is intentionally explicit and CPU-friendly. It uses nested Python loops instead of optimized kernels.

## Mask Helpers

- `causal_additive_mask(...)` creates a standard upper-triangular additive attention mask.
- `expand_token_mask(...)` converts per-token penalties of shape `[B, T, H]` into a full additive attention bias of shape `[B, H, T, T]`.

## Role In DMC

This module is the numerical core behind the “merge previous tokens into the current token” behavior used by the higher-level DMC pooler.
