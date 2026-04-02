from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from kvcrl.config import WarmStartExperimentConfig, load_warmstart_config
from kvcrl.models.tiny_lm import TinyCausalLM
from kvcrl.utils.data import read_text_corpus, sample_text_batch
from kvcrl.utils.distributed import (
    cleanup_distributed,
    init_distributed,
    mean_scalar,
    rank_zero_print,
    unwrap_model,
    wrap_model,
)
from kvcrl.utils.tokenizer import ByteTokenizer


def stage_schedule(config: WarmStartExperimentConfig, step: int) -> tuple[float, float | None]:
    stage = config.warmstart.stage
    total_steps = max(config.warmstart.total_steps, 1)
    progress = step / total_steps

    if stage == "zero_out":
        router_scale = max(config.warmstart.router_zero_end, 1.0 - progress)
        return router_scale, None
    if stage == "retrofit":
        curr_cr = config.warmstart.ramp_start_cr + (
            config.warmstart.target_cr - config.warmstart.ramp_start_cr
        ) * progress
        return 1.0, curr_cr
    if stage == "finetune":
        return 1.0, config.warmstart.target_cr
    raise ValueError(f"Unsupported warm-start stage: {stage}")


def evaluate(
    model: torch.nn.Module,
    tokenizer: ByteTokenizer,
    *,
    eval_text: str | None,
    cfg: WarmStartExperimentConfig,
    rng: random.Random,
    device: torch.device,
    dist_ctx,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        x, y = sample_text_batch(
            tokenizer,
            corpus_text=eval_text,
            batch_size=cfg.warmstart.batch_size,
            seq_len=cfg.warmstart.seq_len,
            rng=rng,
        )
        x = x.to(device)
        y = y.to(device)
        router_scale, target_cr = stage_schedule(cfg, cfg.warmstart.total_steps)
        out = model(x, labels=y, router_scale=router_scale, target_compression_ratio=target_cr)
        ppl = float(torch.exp(out.metrics.lm_loss).item())
        return {
            "eval_loss": mean_scalar(float(out.metrics.lm_loss.item()), dist_ctx, device=device),
            "eval_ppl": mean_scalar(ppl, dist_ctx, device=device),
            "eval_cr": mean_scalar(float(out.metrics.realized_cr.item()), dist_ctx, device=device),
        }


def train(cfg: WarmStartExperimentConfig) -> None:
    dist_ctx = init_distributed(cfg.device)
    seed = cfg.seed + dist_ctx.rank
    random.seed(seed)
    torch.manual_seed(seed)
    if dist_ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    device = dist_ctx.device
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ByteTokenizer()
    train_text = read_text_corpus(cfg.train_text_path) if cfg.train_text_path else None
    eval_text = read_text_corpus(cfg.eval_text_path) if cfg.eval_text_path else train_text

    model = TinyCausalLM(cfg.model).to(device)
    model = wrap_model(model, dist_ctx)
    optimizer = AdamW(model.parameters(), lr=cfg.warmstart.lr)
    rng = random.Random(seed)

    try:
        for step in range(1, cfg.warmstart.total_steps + 1):
            model.train()
            x, y = sample_text_batch(
                tokenizer,
                corpus_text=train_text,
                batch_size=cfg.warmstart.batch_size,
                seq_len=cfg.warmstart.seq_len,
                rng=rng,
            )
            x = x.to(device)
            y = y.to(device)

            router_scale, target_cr = stage_schedule(cfg, step)
            out = model(
                x,
                labels=y,
                router_scale=router_scale,
                target_compression_ratio=target_cr,
            )
            loss = out.metrics.lm_loss + out.metrics.dmc_aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), cfg.warmstart.grad_clip)
            optimizer.step()

            if step % cfg.warmstart.log_every == 0 or step == 1:
                rank_zero_print(
                    dist_ctx,
                    (
                        f"step={step} loss={mean_scalar(float(loss.item()), dist_ctx, device=device):.4f} "
                        f"lm={mean_scalar(float(out.metrics.lm_loss.item()), dist_ctx, device=device):.4f} "
                        f"dmc={mean_scalar(float(out.metrics.dmc_aux_loss.item()), dist_ctx, device=device):.4f} "
                        f"cr={mean_scalar(float(out.metrics.realized_cr.item()), dist_ctx, device=device):.3f} "
                        f"router_scale={router_scale:.3f} target_cr={target_cr}"
                    ),
                )

            if step % cfg.warmstart.eval_every == 0 or step == cfg.warmstart.total_steps:
                metrics = evaluate(
                    model,
                    tokenizer,
                    eval_text=eval_text,
                    cfg=cfg,
                    rng=rng,
                    device=device,
                    dist_ctx=dist_ctx,
                )
                rank_zero_print(
                    dist_ctx,
                    (
                        f"[eval] step={step} loss={metrics['eval_loss']:.4f} "
                        f"ppl={metrics['eval_ppl']:.2f} cr={metrics['eval_cr']:.3f}"
                    ),
                )

        checkpoint_path = output_dir / "warmstart.pt"
        if dist_ctx.is_main_process:
            torch.save({"model": unwrap_model(model).state_dict(), "config": cfg}, checkpoint_path)
            print(f"saved={checkpoint_path}")
    finally:
        cleanup_distributed(dist_ctx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Warm-start DMC on CPU.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(load_warmstart_config(args.config))


if __name__ == "__main__":
    main()
