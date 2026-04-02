from __future__ import annotations

import random
from pathlib import Path

import torch

from kvcrl.utils.tokenizer import ByteTokenizer


def read_text_corpus(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def sample_text_batch(
    tokenizer: ByteTokenizer,
    *,
    corpus_text: str | None,
    batch_size: int,
    seq_len: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    if corpus_text is None:
        corpus_text = (
            "Dynamic Memory Compression enables learned KV compression. "
            "This CPU scaffold exists to validate the RL objective and training flow. "
        ) * 256

    tokens = tokenizer.encode(corpus_text, add_bos=True, add_eos=True)
    if len(tokens) < seq_len + 1:
        repeats = ((seq_len + 1) // max(len(tokens), 1)) + 1
        tokens = tokens * repeats

    sequences: list[list[int]] = []
    targets: list[list[int]] = []
    max_start = max(1, len(tokens) - seq_len - 1)
    for _ in range(batch_size):
        start = rng.randint(0, max_start - 1)
        chunk = tokens[start : start + seq_len + 1]
        sequences.append(chunk[:-1])
        targets.append(chunk[1:])

    x = torch.tensor(sequences, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)
    return x, y
