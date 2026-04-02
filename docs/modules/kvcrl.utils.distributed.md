# `kvcrl.utils.distributed`

## Purpose

This module centralizes the single-node distributed setup used by the warm-start and PPO entrypoints.

## Main Type

- `DistributedContext`

It stores:

- whether distributed mode is enabled,
- the global rank,
- the world size,
- the local rank,
- the selected device.

## Main Functions

- `init_distributed(requested_device)`: inspects environment variables such as `WORLD_SIZE` and initializes `torch.distributed` when needed.
- `wrap_model(model, ctx)`: wraps a model in `DistributedDataParallel` when distributed mode is active.
- `unwrap_model(model)`: returns the underlying module when the model is DDP-wrapped.
- `mean_tensor(...)`: all-reduces a tensor average across ranks.
- `mean_scalar(...)`: convenience wrapper for averaging Python floats.
- `barrier(ctx)`: synchronization helper.
- `cleanup_distributed(ctx)`: destroys the process group.
- `rank_zero_print(ctx, message)`: prints only from rank 0.

## Design Notes

- CUDA uses `nccl`; CPU distributed uses `gloo`.
- Rank 0 owns user-facing logging and checkpoint writes.
- The training loops use averaged metrics for readable logs.

## Scope

This module only targets single-node DDP. It does not implement advanced sharding, elastic launch, or multi-node cluster orchestration.
