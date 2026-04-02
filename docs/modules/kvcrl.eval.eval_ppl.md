# `kvcrl.eval.eval_ppl`

## Purpose

This module provides a minimal perplexity-style evaluation entrypoint.

## What It Does

1. Load the warm-start config.
2. Build a fresh tiny LM.
3. Sample a text batch from the configured evaluation corpus or fallback text.
4. Run the model in evaluation mode.
5. Print loss, perplexity, and realized compression ratio.

## Important Limitation

This script currently instantiates a fresh model and does not load a checkpoint. It is therefore best understood as a wiring check and metric-format example, not a full evaluation pipeline.

## Intended Evolution

The next natural extension is:

- add `--checkpoint`,
- load model weights,
- and make the script compare compressed and uncompressed settings on the same saved model.
