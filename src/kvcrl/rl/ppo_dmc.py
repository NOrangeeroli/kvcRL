from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from kvcrl.config import PPOExperimentConfig, load_ppo_config
from kvcrl.models.tiny_lm import TinyCausalLM
from kvcrl.rl.costs import compression_cost_from_decision_rate, update_dual_lambda
from kvcrl.rl.tasks import SyntheticRetrievalTask
from kvcrl.utils.distributed import (
    cleanup_distributed,
    init_distributed,
    mean_scalar,
    rank_zero_print,
    unwrap_model,
    wrap_model,
)
from kvcrl.utils.tokenizer import ByteTokenizer


def sequence_logprob(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)
    if mask is not None:
        gathered = gathered * mask
    return gathered.sum(dim=-1)


def decode_answers(
    tokenizer: ByteTokenizer,
    generated_tokens: torch.Tensor,
    prompt_lengths: list[int],
) -> list[str]:
    answers: list[str] = []
    for row, prompt_len in enumerate(prompt_lengths):
        suffix = generated_tokens[row, prompt_len:].tolist()
        if tokenizer.eos_token_id in suffix:
            suffix = suffix[: suffix.index(tokenizer.eos_token_id)]
        answers.append(tokenizer.decode(suffix))
    return answers


def build_generation_mask(policy_target: torch.Tensor, prompt_lengths: list[int]) -> torch.Tensor:
    mask = torch.zeros_like(policy_target, dtype=torch.float32)
    for row, prompt_len in enumerate(prompt_lengths):
        start = max(prompt_len - 1, 0)
        mask[row, start:] = 1.0
    return mask


def run(cfg: PPOExperimentConfig) -> None:
    dist_ctx = init_distributed(cfg.device)
    seed = cfg.seed + dist_ctx.rank
    torch.manual_seed(seed)
    if dist_ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    device = dist_ctx.device
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ByteTokenizer()
    base_model = TinyCausalLM(cfg.model).to(device)
    model = wrap_model(base_model, dist_ctx)
    ref_model = copy.deepcopy(unwrap_model(model)).to(device)
    ref_model.eval()
    optimizer = AdamW(model.parameters(), lr=cfg.rl.lr)
    task = SyntheticRetrievalTask(
        tokenizer,
        prompt_bytes=cfg.rl.prompt_bytes,
        answer_bytes=cfg.rl.answer_bytes,
        seed=seed,
    )

    dual_lambda = cfg.rl.cost_coef

    try:
        for step in range(1, cfg.rl.steps + 1):
            examples = task.sample_batch(cfg.rl.rollout_batch_size)
            prompts = task.collate_prompts(examples, device)
            prompt_lengths = [len(item.prompt_ids) for item in examples]

            unwrap_model(model).eval()
            generated, gen_stats = unwrap_model(model).generate(
                prompts,
                max_new_tokens=cfg.rl.max_new_tokens,
                temperature=1.0,
                greedy=False,
                router_scale=1.0,
            )

            generated_answers = decode_answers(tokenizer, generated, prompt_lengths)
            rewards = torch.tensor(task.reward(generated_answers, examples), dtype=torch.float32, device=device)

            policy_input = generated[:, :-1]
            policy_target = generated[:, 1:]
            generation_mask = build_generation_mask(policy_target, prompt_lengths)
            current_out = model(policy_input, router_scale=1.0, target_compression_ratio=None)
            with torch.no_grad():
                ref_out = ref_model(policy_input, router_scale=1.0, target_compression_ratio=None)

            logprob = sequence_logprob(current_out.logits, policy_target, mask=generation_mask)
            with torch.no_grad():
                old_logprob = logprob.detach()
                ref_logprob = sequence_logprob(ref_out.logits, policy_target, mask=generation_mask)

            seq_cost = compression_cost_from_decision_rate(float(current_out.metrics.decision_rate.item()))
            costs = torch.full_like(rewards, seq_cost)
            kl = (logprob - ref_logprob).detach()
            advantages = cfg.rl.reward_scale * rewards - cfg.rl.kl_coef * kl - dual_lambda * costs
            advantages = ((advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)).detach()

            model.train()
            for _ in range(cfg.rl.ppo_epochs):
                permutation = torch.randperm(policy_input.size(0), device=device)
                for start in range(0, policy_input.size(0), cfg.rl.mini_batch_size):
                    idx = permutation[start : start + cfg.rl.mini_batch_size]
                    batch_input = policy_input[idx]
                    batch_target = policy_target[idx]
                    batch_mask = generation_mask[idx]
                    batch_adv = advantages[idx]
                    batch_old_logprob = old_logprob[idx]
                    batch_ref_logprob = ref_logprob[idx]

                    out = model(batch_input, router_scale=1.0, target_compression_ratio=None)
                    new_logprob = sequence_logprob(out.logits, batch_target, mask=batch_mask)
                    ratio = torch.exp(new_logprob - batch_old_logprob)
                    clipped = torch.clamp(ratio, 1.0 - cfg.rl.clip_ratio, 1.0 + cfg.rl.clip_ratio)
                    policy_loss = -torch.min(ratio * batch_adv, clipped * batch_adv).mean()

                    entropy = F.softmax(out.logits, dim=-1) * F.log_softmax(out.logits, dim=-1)
                    entropy_loss = entropy.sum(dim=-1).mean()
                    kl_penalty = (new_logprob - batch_ref_logprob).mean()
                    loss = (
                        policy_loss
                        + cfg.rl.kl_coef * kl_penalty
                        + dual_lambda * compression_cost_from_decision_rate(float(out.metrics.decision_rate.item()))
                        + 0.1 * out.metrics.dmc_aux_loss
                        + cfg.rl.entropy_coef * entropy_loss
                    )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            avg_reward = mean_scalar(float(rewards.mean().item()), dist_ctx, device=device)
            avg_cost = mean_scalar(float(costs.mean().item()), dist_ctx, device=device)
            avg_success = mean_scalar(float((rewards > 0).float().mean().item()), dist_ctx, device=device)
            avg_cr = mean_scalar(float(gen_stats["realized_cr"]), dist_ctx, device=device)

            if cfg.rl.use_lagrangian:
                dual_lambda = update_dual_lambda(dual_lambda, avg_cost, cfg.rl.budget, cfg.rl.dual_lr)

            if step % cfg.rl.log_every == 0 or step == 1:
                rank_zero_print(
                    dist_ctx,
                    (
                        f"step={step} reward={avg_reward:.3f} success={avg_success:.3f} "
                        f"cost={avg_cost:.3f} lambda={dual_lambda:.3f} cr={avg_cr:.3f}"
                    ),
                )

        checkpoint_path = output_dir / "ppo_dmc.pt"
        if dist_ctx.is_main_process:
            torch.save({"model": unwrap_model(model).state_dict(), "config": cfg}, checkpoint_path)
            print(f"saved={checkpoint_path}")
    finally:
        cleanup_distributed(dist_ctx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-first PPO with DMC")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(load_ppo_config(args.config))


if __name__ == "__main__":
    main()
