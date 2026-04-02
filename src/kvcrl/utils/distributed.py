from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def init_distributed(requested_device: str) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if requested_device == "cpu":
        device = torch.device("cpu")
    elif requested_device in {"cuda", "auto"}:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}" if distributed else "cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(requested_device)

    if distributed and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(backend=backend)

    if device.type == "cuda":
        torch.cuda.set_device(device)

    return DistributedContext(
        enabled=distributed,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
    )


def wrap_model(model: torch.nn.Module, ctx: DistributedContext) -> torch.nn.Module:
    if not ctx.enabled:
        return model
    if ctx.device.type == "cuda":
        return DistributedDataParallel(
            model,
            device_ids=[ctx.local_rank],
            output_device=ctx.local_rank,
            broadcast_buffers=False,
        )
    return DistributedDataParallel(model, broadcast_buffers=False)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def mean_tensor(value: torch.Tensor, ctx: DistributedContext) -> torch.Tensor:
    if not ctx.enabled:
        return value
    reduced = value.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= ctx.world_size
    return reduced


def mean_scalar(value: float, ctx: DistributedContext, *, device: torch.device) -> float:
    tensor = torch.tensor([value], dtype=torch.float32, device=device)
    return float(mean_tensor(tensor, ctx).item())


def barrier(ctx: DistributedContext) -> None:
    if ctx.enabled:
        dist.barrier()


def cleanup_distributed(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()


def rank_zero_print(ctx: DistributedContext, message: str) -> None:
    if ctx.is_main_process:
        print(message)
