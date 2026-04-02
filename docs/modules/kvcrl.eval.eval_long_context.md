# `kvcrl.eval.eval_long_context`

## Purpose

This module provides a minimal long-context-style evaluation entrypoint using the synthetic retrieval task.

## What It Does

1. Load the PPO config.
2. Build a fresh tiny LM.
3. Sample retrieval prompts.
4. Generate answers greedily.
5. Score exact-match accuracy.
6. Print accuracy, realized compression ratio, and decision rate.

## Reused Components

- `SyntheticRetrievalTask` from `kvcrl.rl.tasks`
- `decode_answers(...)` from `kvcrl.rl.ppo_dmc`

## Important Limitation

Like `eval_ppl`, this script currently does not load a saved checkpoint. It is a simple executable example of the evaluation contract, not yet a full benchmarking harness.
