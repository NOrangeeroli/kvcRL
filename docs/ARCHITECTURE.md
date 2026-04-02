# Architecture Overview

## Goal

This repository is a research scaffold for:

- joint optimization of a language model policy,
- a learnable KV compression module,
- and an explicit compression-aware RL objective.

The first learnable compression method implemented here is Dynamic Memory Compression (DMC).

## What Is Actually Implemented

The current codebase is intentionally CPU-first and research-oriented:

- a tiny decoder-only language model in PyTorch,
- a DMC-style full-sequence compression path used during training,
- a minimal online cache abstraction for future decode-time integration,
- a three-stage warm-start trainer,
- a PPO-style RL trainer with a compression cost term and optional dual update,
- single-node multi-GPU support through DDP,
- CPU tests and GPU smoke tests.

It is not yet a production inference stack. It does not include FlashAttention kernels, paged KV kernels, or a large pretrained backbone.

## High-Level Data Flow

### Warm-Start Path

1. Load YAML config into dataclasses.
2. Build the tiny LM with DMC-enabled attention.
3. Sample token sequences from a text corpus or fallback text.
4. Run forward pass with DMC active.
5. Optimize `lm_loss + dmc_aux_loss`.
6. Save a checkpoint.

### RL Path

1. Sample synthetic long-context retrieval prompts.
2. Generate responses with the current policy.
3. Score task reward from exact answer match.
4. Estimate KL to a frozen reference model.
5. Convert DMC behavior into a compression cost.
6. Run PPO updates with reward, KL, and cost.
7. Optionally update the dual variable for a budget constraint.

## Package Map

- `kvcrl.config`: dataclass configuration loading.
- `kvcrl.utils.*`: tokenizer, text batching, and DDP helpers.
- `kvcrl.dmc.*`: DMC math, routing, and a minimal online cache.
- `kvcrl.models.tiny_lm`: tiny decoder-only LM with DMC attention.
- `kvcrl.train.warm_start`: staged non-RL DMC training.
- `kvcrl.rl.*`: cost definition, synthetic task, and PPO loop.
- `kvcrl.eval.*`: evaluation entrypoints.

## DMC Design In This Repository

The DMC implementation follows the high-level paper idea rather than the NVIDIA kernel stack:

- the last feature dimension in Q/K acts like a routing/weight channel,
- K decides whether to append or merge,
- Q provides merge weights,
- `poolsum` computes weighted windowed accumulation,
- the model records decision rate and realized compression ratio,
- a simple auxiliary loss encourages the target compression ratio.

This keeps the implementation small enough to run locally while preserving the research structure needed for later migration to a larger model and real cache kernels.

## Distributed Execution

Both training entrypoints support single-node DDP:

- `torchrun` sets `RANK`, `WORLD_SIZE`, and `LOCAL_RANK`,
- one process is placed on each GPU,
- losses and metrics are averaged across ranks for logging,
- only rank 0 writes the final checkpoint.

## Current Limitations

- The LM is tiny and randomly initialized.
- Generation uses full-prefix rescoring, not a real compressed incremental decode loop.
- The RL task is synthetic and exists to validate the objective plumbing.
- Evaluation scripts instantiate a fresh model unless you add checkpoint loading.

These are deliberate simplifications for the current development stage.
