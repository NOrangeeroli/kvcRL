# kvcRL

This repository is now a CPU-first implementation scaffold for your research direction: joint RL fine-tuning of a language model and a learnable KV compressor, with Dynamic Memory Compression (DMC) as the first learnable compression method.

The implementation here is intentionally development-oriented:

- It uses `uv` for environment management.
- It avoids GPU-only dependencies in the local environment.
- It provides a runnable tiny decoder-only LM, DMC modules, warm-start training, PPO-style RL, and CPU-only tests.
- It keeps the real GPU serving/training setup documented separately, because the eventual research environment should use optimized kernels and larger models.

## What is implemented

- A byte-level tokenizer, so the code runs without external tokenizers.
- A tiny causal LM in PyTorch.
- A DMC-style pooling module based on online merge decisions and weighted KV accumulation.
- A three-stage DMC warm-start pipeline:
  - stage 1: zero/decay routing neuron
  - stage 2: ramp compression target
  - stage 3: fixed compression finetune
- A PPO-style RL loop for a synthetic long-context retrieval task.
- CPU-only evaluation scripts for perplexity and long-context retrieval accuracy.
- CPU-only tests for the DMC math, model forward/generation, and dual update logic.

## CPU Development Environment

The local development flow uses `uv`.

```bash
uv venv .venv
uv sync --extra dev
```

Run commands with `uv run`:

```bash
uv run pytest
uv run kvcrl-warmstart --config configs/dmc_warmstart.yaml
uv run kvcrl-ppo --config configs/ppo_dmc.yaml
uv run kvcrl-eval-ppl --config configs/dmc_warmstart.yaml
uv run kvcrl-eval-long --config configs/ppo_dmc.yaml
```

## GPU Environment

The local CPU environment stays intentionally GPU-free. On a real GPU node, keep using `uv`, but replace the CPU PyTorch wheel inside the project environment with a CUDA-enabled wheel that matches the cluster driver stack.

Example on a CUDA node:

```bash
uv venv .venv
uv sync --extra dev --frozen

# Replace the CPU torch wheel with a CUDA build.
# Pick the backend that matches the node image and driver stack.
uv pip install --python .venv/bin/python --reinstall torch --torch-backend cu124
```

Notes:

- `cu124` is only an example. Use the backend that matches the target node.
- The project code itself does not require FlashAttention or Triton for these smoke runs.
- For serious scaling experiments, you should still move to a separate optimized environment with larger models and real cache kernels.

## Multi-GPU Runs

Both training entrypoints now support single-node distributed execution with `torchrun`.

Warm-start on 4 GPUs:

```bash
uv run torchrun --standalone --nproc_per_node=4 \
  -m kvcrl.train.warm_start \
  --config configs/dmc_warmstart_gpu.yaml
```

PPO on 4 GPUs:

```bash
uv run torchrun --standalone --nproc_per_node=4 \
  -m kvcrl.rl.ppo_dmc \
  --config configs/ppo_dmc_gpu.yaml
```

The distributed path is single-node DDP:

- one process per GPU,
- `LOCAL_RANK` selects the device,
- gradients are synchronized across ranks,
- only rank 0 writes the final checkpoint.

## Real Research Environment

This repository deliberately does not install GPU-specific packages in the local CPU environment.

For the real environment, the README from the official DMC implementation is still the right reference direction:

- use a GPU-capable machine,
- use a container or environment matched to the target CUDA stack,
- install optimized attention/cache packages there,
- integrate a larger backbone and real decode-time cache kernels.

In practice, the real setup for serious experiments should include some combination of:

- CUDA-enabled PyTorch
- FlashAttention
- Triton kernels where needed
- a larger backbone model
- a real paged KV cache path

That environment should be separate from the CPU development environment above.

## Code Layout

- `src/kvcrl/dmc/`: DMC pooler and compression math
- `src/kvcrl/models/`: tiny decoder-only LM with DMC attention
- `src/kvcrl/train/`: warm-start training entrypoint
- `src/kvcrl/rl/`: PPO-style RL, costs, and synthetic retrieval task
- `src/kvcrl/eval/`: evaluation scripts
- `configs/`: baseline YAML configs

## Documentation

- Architecture overview: `docs/ARCHITECTURE.md`
- Module index: `docs/modules/INDEX.md`
- One markdown document is provided for each source module under `src/kvcrl/`

## GPU Smoke Tests

GPU smoke tests are included but are skipped automatically when CUDA is not available.

Single-GPU smoke test:

```bash
uv run pytest -m gpu tests/test_gpu_smoke.py -k single_gpu
```

Multi-GPU smoke tests on a node with at least 2 visible GPUs:

```bash
uv run pytest -m multi_gpu tests/test_gpu_smoke.py
```

The multi-GPU tests launch `torchrun` and check that:

- warm-start can complete a short DDP run, and
- PPO can complete a short DDP run.

## Notes

- The current implementation is designed to validate the learning pipeline and objective design on CPU.
- It does not claim GPU throughput gains in this environment.
- The RL task is synthetic by design so that the code is runnable and testable locally without external infrastructure.
- The generation path currently uses full-prefix rescoring for simplicity on CPU. A minimal online DMC cache state is included in the codebase for future decode-path integration.
