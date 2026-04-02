from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from kvcrl.utils.tokenizer import ByteTokenizer


@dataclass
class RetrievalExample:
    prompt_text: str
    answer_text: str
    prompt_ids: list[int]
    answer_ids: list[int]


class SyntheticRetrievalTask:
    def __init__(self, tokenizer: ByteTokenizer, *, prompt_bytes: int, answer_bytes: int, seed: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_bytes = prompt_bytes
        self.answer_bytes = answer_bytes
        self.rng = random.Random(seed)

    def sample_batch(self, batch_size: int) -> list[RetrievalExample]:
        examples: list[RetrievalExample] = []
        for _ in range(batch_size):
            haystack = [self.rng.randrange(97, 123) for _ in range(self.prompt_bytes)]
            start = self.rng.randrange(0, self.prompt_bytes - self.answer_bytes + 1)
            answer_bytes = haystack[start : start + self.answer_bytes]
            prompt_text = (
                "Memorize this byte stream and return the marked span.\n"
                f"Context: {bytes(haystack).decode('utf-8', errors='ignore')}\n"
                f"Span start: {start:03d}\n"
                f"Span length: {self.answer_bytes:03d}\n"
                "Answer:"
            )
            answer_text = bytes(answer_bytes).decode("utf-8", errors="ignore")
            prompt_ids = self.tokenizer.encode(prompt_text, add_bos=True)
            answer_ids = self.tokenizer.encode(answer_text, add_eos=True)
            examples.append(
                RetrievalExample(
                    prompt_text=prompt_text,
                    answer_text=answer_text,
                    prompt_ids=prompt_ids,
                    answer_ids=answer_ids,
                )
            )
        return examples

    def collate_prompts(self, examples: list[RetrievalExample], device: torch.device) -> torch.Tensor:
        max_len = max(len(item.prompt_ids) for item in examples)
        tokens = torch.full((len(examples), max_len), self.tokenizer.pad_token_id, dtype=torch.long)
        for idx, example in enumerate(examples):
            tokens[idx, : len(example.prompt_ids)] = torch.tensor(example.prompt_ids, dtype=torch.long)
        return tokens.to(device)

    def reward(self, generated: list[str], examples: list[RetrievalExample]) -> list[float]:
        rewards: list[float] = []
        for gen, example in zip(generated, examples, strict=True):
            rewards.append(1.0 if gen.strip() == example.answer_text.strip() else 0.0)
        return rewards
