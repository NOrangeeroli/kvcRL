from __future__ import annotations

import argparse
import math

import torch

from kvcrl.config import load_warmstart_config
from kvcrl.models.tiny_lm import TinyCausalLM
from kvcrl.utils.data import read_text_corpus, sample_text_batch
from kvcrl.utils.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate perplexity")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_warmstart_config(args.config)
    tokenizer = ByteTokenizer()
    device = torch.device(cfg.device)
    model = TinyCausalLM(cfg.model).to(device)
    model.eval()

    corpus = read_text_corpus(cfg.eval_text_path) if cfg.eval_text_path else None
    x, y = sample_text_batch(
        tokenizer,
        corpus_text=corpus,
        batch_size=cfg.warmstart.batch_size,
        seq_len=cfg.warmstart.seq_len,
        rng=__import__("random").Random(cfg.seed),
    )
    with torch.no_grad():
        out = model(x.to(device), labels=y.to(device), router_scale=1.0, target_compression_ratio=None)
    ppl = math.exp(float(out.metrics.lm_loss.item()))
    print(f"loss={out.metrics.lm_loss.item():.4f} ppl={ppl:.2f} cr={out.metrics.realized_cr.item():.3f}")


if __name__ == "__main__":
    main()
