# `kvcrl.rl.tasks`

## Purpose

This module defines the synthetic RL task used by the PPO trainer.

## Main Types

- `RetrievalExample`
- `SyntheticRetrievalTask`

## Task Design

The task samples a random byte string and asks the model to return a marked span from that context.

Each example contains:

- `prompt_text`,
- `answer_text`,
- tokenized prompt ids,
- tokenized answer ids.

## Main Methods

- `sample_batch(batch_size)`: creates retrieval examples.
- `collate_prompts(examples, device)`: pads prompt tokens into a batch tensor.
- `reward(generated, examples)`: returns `1.0` for exact answer match and `0.0` otherwise.

## Why This Task Exists

It is:

- cheap to generate,
- long-context in spirit,
- deterministic to score,
- and independent of external reward models or datasets.

This makes it suitable for validating the RL pipeline and compression-aware objective before moving to a real task.
