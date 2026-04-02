# `kvcrl.train.warm_start`

## Purpose

This module implements the non-RL DMC warm-start procedure.

## Why Warm-Start Exists

The research report emphasizes that directly turning on RL and compression together can be unstable. This module gives the compressor a supervised adaptation phase before PPO.

## Main Functions

- `stage_schedule(...)`
- `evaluate(...)`
- `train(...)`
- `main()`

## Stage Schedule

`stage_schedule(...)` implements three regimes:

- `zero_out`: gradually suppresses the routing signal,
- `retrofit`: ramps target compression ratio from a mild value to a stronger value,
- `finetune`: keeps a fixed target compression ratio.

## Training Loop

`train(...)` does the following:

1. initialize distributed context if launched with `torchrun`,
2. seed per-rank randomness,
3. build tokenizer and model,
4. sample random next-token batches,
5. run the model with DMC enabled,
6. optimize `lm_loss + dmc_aux_loss`,
7. evaluate periodically,
8. save a checkpoint on rank 0.

## Logging

The loop logs:

- total loss,
- LM loss,
- DMC auxiliary loss,
- realized compression ratio,
- current routing scale or target compression ratio.

In distributed mode, these values are averaged across ranks before logging.
