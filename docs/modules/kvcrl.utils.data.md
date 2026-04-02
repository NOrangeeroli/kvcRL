# `kvcrl.utils.data`

## Purpose

This module supplies simple text-corpus loading and next-token training batches for the warm-start path.

## Main Functions

- `read_text_corpus(path)`: loads a UTF-8 text file into memory.
- `sample_text_batch(...)`: samples random fixed-length next-token examples.

## `sample_text_batch` Behavior

- Uses the repository byte tokenizer.
- Falls back to built-in placeholder text if no corpus is supplied.
- Adds BOS and EOS around the corpus text.
- Repeats the token stream if the corpus is shorter than the requested sequence length.
- Samples random subsequences of length `seq_len + 1`.
- Returns:
  - `x`: input tokens,
  - `y`: next-token labels.

## Why This Is Simple

The current warm-start trainer is intended to validate the DMC training path, not to be a full dataset pipeline. This module keeps the batching logic minimal and deterministic enough for tests.
