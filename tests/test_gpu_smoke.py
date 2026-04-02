from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _write_temp_config(tmp_path: Path, src_name: str, *, output_dir_name: str, updates: dict) -> Path:
    src_path = ROOT / "configs" / src_name
    with src_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    def merge(dst: dict, patch: dict) -> None:
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                merge(dst[key], value)
            else:
                dst[key] = value

    merge(config, updates)
    config["output_dir"] = str(tmp_path / output_dir_name)
    out_path = tmp_path / src_name
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return out_path


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this smoke test")
def test_gpu_warmstart_single_gpu_smoke(tmp_path: Path) -> None:
    config_path = _write_temp_config(
        tmp_path,
        "dmc_warmstart_gpu.yaml",
        output_dir_name="gpu_single_warmstart",
        updates={"warmstart": {"total_steps": 2, "log_every": 1, "eval_every": 2}},
    )
    subprocess.run(
        [sys.executable, "-m", "kvcrl.train.warm_start", "--config", str(config_path)],
        cwd=ROOT,
        check=True,
    )
    assert (tmp_path / "gpu_single_warmstart" / "warmstart.pt").exists()


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="At least two CUDA devices are required")
def test_gpu_warmstart_multi_gpu_smoke(tmp_path: Path) -> None:
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        pytest.skip("torchrun is not available in PATH")

    config_path = _write_temp_config(
        tmp_path,
        "dmc_warmstart_gpu.yaml",
        output_dir_name="gpu_multi_warmstart",
        updates={"warmstart": {"total_steps": 2, "log_every": 1, "eval_every": 2}},
    )
    subprocess.run(
        [
            torchrun,
            "--standalone",
            "--nproc_per_node=2",
            "-m",
            "kvcrl.train.warm_start",
            "--config",
            str(config_path),
        ],
        cwd=ROOT,
        check=True,
    )
    assert (tmp_path / "gpu_multi_warmstart" / "warmstart.pt").exists()


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="At least two CUDA devices are required")
def test_gpu_ppo_multi_gpu_smoke(tmp_path: Path) -> None:
    torchrun = shutil.which("torchrun")
    if torchrun is None:
        pytest.skip("torchrun is not available in PATH")

    config_path = _write_temp_config(
        tmp_path,
        "ppo_dmc_gpu.yaml",
        output_dir_name="gpu_multi_ppo",
        updates={"rl": {"steps": 2, "rollout_batch_size": 4, "mini_batch_size": 2, "log_every": 1}},
    )
    subprocess.run(
        [
            torchrun,
            "--standalone",
            "--nproc_per_node=2",
            "-m",
            "kvcrl.rl.ppo_dmc",
            "--config",
            str(config_path),
        ],
        cwd=ROOT,
        check=True,
    )
    assert (tmp_path / "gpu_multi_ppo" / "ppo_dmc.pt").exists()
