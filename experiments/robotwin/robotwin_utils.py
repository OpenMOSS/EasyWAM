"""RoboTwin task discovery, configuration and policy launch helpers."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_TASK_CONFIG_ROOT = Path("env_cfg/task_config")

PHASE_BY_TASK_CONFIG = {"demo_clean": "clean", "demo_randomized": "random"}


def select_task_phases(task_configs):
    if (
        not task_configs
        or any(not isinstance(config, str) or config not in PHASE_BY_TASK_CONFIG for config in task_configs)
        or len(set(task_configs)) != len(task_configs)
    ):
        raise ValueError(
            "MULTIRUN.task_configs must select demo_clean, demo_randomized, or both, without duplicates."
        )
    return [(PHASE_BY_TASK_CONFIG[config], config) for config in task_configs]


def validate_robotwin_root(robotwin_root: Path, eval_script: str) -> Path:
    root = robotwin_root.expanduser().resolve()
    required = (
        Path(eval_script),
        ROBOTWIN_TASK_CONFIG_ROOT / "_eval_step_limit.yml",
        ROBOTWIN_TASK_CONFIG_ROOT / "demo_clean.yml",
        ROBOTWIN_TASK_CONFIG_ROOT / "demo_randomized.yml",
        Path("XPolicyLab/client_server/ws/model_server.py"),
    )
    missing = [str(path) for path in required if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Invalid RoboTwin checkout at {root}; missing: {', '.join(missing)}. "
            "Clone it with --recurse-submodules."
        )
    return root


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in {"", "none", "null"} else text


def build_eval_command(
    *,
    robotwin_root: Path,
    eval_script: str,
    task_name: str,
    task_config: str,
    policy_name: str,
    checkpoint_tag: str,
    host: str,
    port: int,
    env_cfg_type: str,
    action_type: str,
    seed: int,
    episodes: int,
    instruction_type: str | None,
) -> list[str]:
    if action_type != "joint":
        raise ValueError("EasyWAM RoboTwin evaluation supports action_type=joint.")
    command = [
        sys.executable,
        "-u",
        str(robotwin_root / eval_script),
        "--bench_name",
        "RoboTwin",
        "--task_name",
        task_name,
        "--env_cfg_type",
        env_cfg_type,
        "--policy_name",
        policy_name,
        "--host",
        host,
        "--port",
        str(port),
        "--protocol",
        "ws",
        "--root_dir",
        str(robotwin_root),
        "--device_id",
        "0",
        "--additional_info",
        f"ckpt_name={checkpoint_tag},action_type={action_type}",
        "--seed",
        str(seed),
        "--task_config",
        task_config,
        "--test_num",
        str(episodes),
    ]
    if instruction_type is not None:
        command.extend(("--instruction_type", instruction_type))
    return command


def prepare_phase_root(robotwin_root: Path, phase_root: Path) -> None:
    """Expose RoboTwin's relative assets while keeping output local to this phase."""
    assets = (robotwin_root / "assets").resolve()
    if not assets.is_dir():
        raise FileNotFoundError(f"RoboTwin assets directory not found: {assets}")
    phase_root.mkdir(parents=True, exist_ok=True)
    asset_link = phase_root / "assets"
    try:
        asset_link.symlink_to(assets, target_is_directory=True)
    except FileExistsError:
        if not asset_link.is_symlink() or asset_link.resolve() != assets:
            raise FileExistsError(f"Expected {asset_link} to link to {assets}") from None


def _resolve_path(path_str: str, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _resolve_optional_path(path_value: Any, *, base: Path) -> Path | None:
    if path_value is None:
        return None
    text = str(path_value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    return _resolve_path(text, base=base)


def _resolve_dataset_stats_path(cfg: DictConfig, ckpt_path: Path) -> Path:
    explicit = _resolve_optional_path(
        cfg.EVALUATION.dataset_stats_path, base=PROJECT_ROOT
    )
    candidates = ([explicit] if explicit is not None else []) + [
        (parent / "dataset_stats.json").resolve()
        for parent in list(ckpt_path.parents)[:4]
    ]
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass "
        "EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    parts = ckpt_path.resolve().parts
    if "runs" in parts:
        index = parts.index("runs")
        if index + 2 < len(parts):
            return f"{parts[index + 1]}_{parts[index + 2]}"
    return ckpt_path.stem


def _load_all_tasks(robotwin_root: Path) -> list[str]:
    task_file = robotwin_root / "env_cfg" / "task_config" / "_eval_step_limit.yml"
    payload = yaml.safe_load(task_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Invalid task map: {task_file}")
    return list(dict.fromkeys(str(key) for key in payload))
