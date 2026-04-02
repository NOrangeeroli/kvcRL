# `kvcrl.rl.ppo_dmc`

## Purpose

This module implements a PPO-style RL loop that jointly trains the policy and the DMC-enabled forward pass.

## Main Helper Functions

- `sequence_logprob(...)`: sums token log-probabilities, optionally under a mask.
- `decode_answers(...)`: extracts generated suffixes after the prompt.
- `build_generation_mask(...)`: masks PPO log-prob calculations to generated tokens only.

## Main Entry

- `run(cfg)`

## PPO Flow

For each RL step:

1. Sample synthetic retrieval prompts.
2. Generate answers with the current model.
3. Compute task rewards from exact answer match.
4. Run the current policy and frozen reference model on the full generated sequence.
5. Compute masked sequence log-probabilities.
6. Build advantages from reward, KL penalty, and compression cost.
7. Run PPO minibatch updates.
8. Optionally update the dual variable for the budget constraint.
9. Save a rank-0 checkpoint at the end.

## Compression-Aware Part

The current PPO loss includes:

- policy loss,
- KL penalty,
- compression-cost penalty through `dual_lambda`,
- a small DMC auxiliary term,
- entropy regularization.

This is the main place where the project operationalizes the research goal of joint RL plus learnable KV compression.

## Distributed Behavior

This module supports single-node DDP:

- `torchrun` launches one process per GPU,
- each rank samples its own rollouts,
- scalar metrics are averaged for logging,
- only rank 0 saves the checkpoint.

## Current Limitations

- The reference model is a frozen copy of the tiny model, not a pretrained baseline.
- Value-function learning is not implemented.
- The task is synthetic.
- Generation still uses full-prefix rescoring.
