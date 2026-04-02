# `kvcrl.config`

## Purpose

This module defines the configuration schema for the whole project and loads YAML files into nested dataclasses.

## Main Types

- `ModelConfig`: tiny LM and DMC hyperparameters.
- `WarmStartConfig`: non-RL warm-start schedule and optimizer settings.
- `PPOConfig`: RL hyperparameters, rollout settings, and constraint settings.
- `WarmStartExperimentConfig`: top-level warm-start experiment config.
- `PPOExperimentConfig`: top-level PPO experiment config.

## Main Functions

- `_construct(...)`: recursively instantiates nested dataclasses from dictionaries.
- `load_yaml(...)`: loads a YAML file and validates that the top level is a mapping.
- `load_warmstart_config(...)`: returns `WarmStartExperimentConfig`.
- `load_ppo_config(...)`: returns `PPOExperimentConfig`.

## Design Notes

- `field(default_factory=...)` is used so nested configs are safe dataclass defaults.
- `get_type_hints(...)` is used to detect nested dataclass fields correctly.
- The loader ignores unknown keys only indirectly by only pulling keys that match dataclass fields.

## Where It Is Used

- `train.warm_start` loads warm-start configs.
- `rl.ppo_dmc` loads PPO configs.
- `eval.*` entrypoints reuse the same config structures.
