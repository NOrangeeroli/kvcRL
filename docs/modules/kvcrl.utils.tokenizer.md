# `kvcrl.utils.tokenizer`

## Purpose

This module provides the smallest possible tokenizer that lets the repository run without external vocabulary files or tokenizer packages.

## Main Type

- `ByteTokenizer`

## Behavior

- Maps raw UTF-8 bytes directly to token ids `0..255`.
- Reserves:
  - `256` for PAD,
  - `257` for BOS,
  - `258` for EOS.
- Reports `vocab_size = 259`.

## Main Methods

- `encode(text, add_bos=False, add_eos=False)`: converts text to byte tokens.
- `decode(token_ids)`: converts byte tokens back to text and ignores non-byte ids.

## Why This Exists

- It removes the need for Hugging Face tokenizers or model-specific vocabulary assets.
- It keeps every training and test path runnable on a fresh local machine.

## Limitations

- It is not linguistically efficient.
- Sequence lengths are longer than with subword tokenization.
- It is only a development convenience, not the final research tokenizer.
