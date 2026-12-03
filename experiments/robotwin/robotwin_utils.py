"""RoboTwin task discovery, configuration and policy launch helpers."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_ID = "robotwin2-native-step-lim-v3"
RUNTIME_COMMIT = "0fe7d15a86ae19d9411a52520683039cfc81d9ff"
SEED_SHA256 = "fcf53b772ab56fb689d041a2ab67b1ad28c42b219fc241e370b72e440aa073bc"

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


def load_runtime(install_dir, *, create_only=False):
    manifest = json.loads((install_dir / "benchmark-manifest.json").read_text(encoding="utf-8"))
    runtime = manifest["runtime"]
    protocol = manifest["benchmark_protocols"]["robotwin"]
    if protocol["protocol_id"] != PROTOCOL_ID or protocol["robotwin_runtime_commit"] != RUNTIME_COMMIT:
        raise ValueError(f"RoboTwin requires a prepared {PROTOCOL_ID} runtime.")
    root = install_dir / runtime["benchmark_root"]
    if not create_only:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if commit != RUNTIME_COMMIT:
            raise ValueError(f"Prepared RoboTwin runtime must be at {RUNTIME_COMMIT}, found {commit}.")
        for file in ("benchmark_python", "launcher_path", "deploy_policy_path"):
            if not (install_dir / runtime[file]).is_file():
                raise FileNotFoundError(install_dir / runtime[file])
    return root, runtime, protocol["tasks"]


def build_episode_manifest(install_dir, output, selected, count, task_name, *, create_only=False):
    from experiments.result_io import prepare_episodes

    root, runtime, tasks = load_runtime(install_dir, create_only=create_only)
    if not 1 <= count <= 100:
        raise ValueError("RoboTwin requires between 1 and 100 episodes per selected task.")
    if task_name is not None:
        if task_name not in tasks:
            raise ValueError(f"Unknown RoboTwin task {task_name}.")
        tasks = [task_name]
    horizons = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text(encoding="utf-8"))
    archive_path = install_dir / runtime["seed_cache_archive_path"]
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != SEED_SHA256:
        raise ValueError(f"RoboTwin v3 seed archive checksum mismatch: {archive_path}")

    jobs = []
    with tarfile.open(archive_path, "r:gz") as archive:
        for phase, suite in selected:
            for task in tasks:
                relative = Path("seed-cache") / suite / f"{task}.pkl"
                with archive.extractfile(relative.as_posix()) as handle:
                    data = handle.read()
                cache = output / relative
                cache.parent.mkdir(parents=True, exist_ok=True)
                if cache.exists() and cache.read_bytes() != data:
                    raise ValueError(f"RoboTwin cached inputs differ: {cache}")
                if not cache.exists():
                    temporary = cache.with_suffix(".tmp")
                    temporary.write_bytes(data)
                    temporary.replace(cache)
                entries = pickle.loads(data)
                if len(entries) != 100:
                    raise ValueError(f"RoboTwin v3 requires 100 cached inputs for {suite}/{task}.")
                for index, entry in enumerate(entries[:count]):
                    jobs.append({
                        "task_name": task, "phase": phase, "task_config": suite,
                        "episode_id": index, "seed": int(entry["seed"]),
                        "episode_protocol": PROTOCOL_ID, "max_steps": int(horizons[task]),
                    })
    return tasks, prepare_episodes(output, jobs)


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
