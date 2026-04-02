from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 259
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    max_seq_len: int = 256
    dropout: float = 0.0
    dmc_window_size: int = 8
    dmc_init_val: float = 5.0
    dmc_temp: float = 0.5


@dataclass
class WarmStartConfig:
    stage: str = "retrofit"
    total_steps: int = 60
    batch_size: int = 8
    seq_len: int = 96
    lr: float = 3e-4
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 20
    ramp_start_cr: float = 1.0
    target_cr: float = 2.0
    router_zero_end: float = 0.0


@dataclass
class PPOConfig:
    steps: int = 20
    rollout_batch_size: int = 8
    ppo_epochs: int = 2
    mini_batch_size: int = 4
    prompt_bytes: int = 48
    answer_bytes: int = 4
    max_new_tokens: int = 4
    lr: float = 2e-4
    clip_ratio: float = 0.2
    kl_coef: float = 0.02
    entropy_coef: float = 1e-3
    reward_scale: float = 1.0
    cost_coef: float = 0.0
    use_lagrangian: bool = True
    budget: float = 0.7
    dual_lr: float = 0.05
    log_every: int = 5


@dataclass
class WarmStartExperimentConfig:
    seed: int = 7
    device: str = "cpu"
    train_text_path: str | None = None
    eval_text_path: str | None = None
    output_dir: str = "outputs/warmstart"
    warmstart: WarmStartConfig = field(default_factory=WarmStartConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


@dataclass
class PPOExperimentConfig:
    seed: int = 11
    device: str = "cpu"
    output_dir: str = "outputs/ppo"
    model: ModelConfig = field(default_factory=ModelConfig)
    rl: PPOConfig = field(default_factory=PPOConfig)


def _construct(dataclass_type: type[Any], data: dict[str, Any]) -> Any:
    field_names = dataclass_type.__dataclass_fields__.keys()
    type_hints = get_type_hints(dataclass_type)
    kwargs: dict[str, Any] = {}
    for name in field_names:
        if name not in data:
            continue
        value = data[name]
        field_type = type_hints.get(name, dataclass_type.__dataclass_fields__[name].type)
        if hasattr(field_type, "__dataclass_fields__"):
            kwargs[name] = _construct(field_type, value)
        else:
            kwargs[name] = value
    return dataclass_type(**kwargs)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping in config file: {path}")
    return raw


def load_warmstart_config(path: str | Path) -> WarmStartExperimentConfig:
    return _construct(WarmStartExperimentConfig, load_yaml(path))


def load_ppo_config(path: str | Path) -> PPOExperimentConfig:
    return _construct(PPOExperimentConfig, load_yaml(path))
