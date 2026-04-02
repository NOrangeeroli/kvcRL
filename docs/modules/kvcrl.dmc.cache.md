# `kvcrl.dmc.cache`

## Purpose

This module provides a minimal online cache abstraction for DMC-like merge behavior during autoregressive decoding.

## Main Types

- `OnlineDMCStats`
- `OnlineDMCState`

## Why It Exists

The current `TinyCausalLM.generate(...)` method still uses full-prefix rescoring for simplicity. This module exists so the repository also contains a decode-oriented compression object, which is the right direction for future work.

## `OnlineDMCState`

The cache tracks per-batch, per-head lists of:

- stored keys,
- stored values,
- accumulated weights.

## Main Method

- `append(query_t, key_t, value_t)`

For each batch/head pair:

- compute a routing probability from the last key dimension,
- compute a merge weight from the last query dimension,
- either merge into the most recent stored slot or append a new slot.

## Statistics

- `stats()` reports:
  - number of decode steps processed,
  - number of stored slots,
  - realized compression ratio.

## Limitations

- It is not yet connected to the generation path.
- It does not expose real attention reads from compressed cache.
- It is a stepping-stone toward a true incremental DMC decode implementation.
