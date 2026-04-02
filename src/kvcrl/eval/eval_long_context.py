from __future__ import annotations

import argparse

import torch

from kvcrl.config import load_ppo_config
from kvcrl.models.tiny_lm import TinyCausalLM
from kvcrl.rl.ppo_dmc import decode_answers
from kvcrl.rl.tasks import SyntheticRetrievalTask
from kvcrl.utils.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic long-context retrieval")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_ppo_config(args.config)
    tokenizer = ByteTokenizer()
    device = torch.device(cfg.device)
    model = TinyCausalLM(cfg.model).to(device)
    model.eval()

    task = SyntheticRetrievalTask(
        tokenizer,
        prompt_bytes=cfg.rl.prompt_bytes,
        answer_bytes=cfg.rl.answer_bytes,
        seed=cfg.seed,
    )
    examples = task.sample_batch(cfg.rl.rollout_batch_size)
    prompts = task.collate_prompts(examples, device)
    prompt_lengths = [len(item.prompt_ids) for item in examples]

    with torch.no_grad():
        generated, stats = model.generate(
            prompts,
            max_new_tokens=cfg.rl.max_new_tokens,
            temperature=0.0,
            greedy=True,
        )
    answers = decode_answers(tokenizer, generated, prompt_lengths)
    rewards = task.reward(answers, examples)
    accuracy = sum(rewards) / max(len(rewards), 1)
    print(f"accuracy={accuracy:.3f} cr={stats['realized_cr']:.3f} decision_rate={stats['decision_rate']:.3f}")


if __name__ == "__main__":
    main()
