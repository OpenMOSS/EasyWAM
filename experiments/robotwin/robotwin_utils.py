"""RoboTwin task discovery, configuration and policy launch helpers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_ID = "robotwin-prepared-scenes-v1"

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


def scene_specs(root, directory, selected, count, task_name, *, seed):
    if not 1 <= count <= 100:
        raise ValueError("RoboTwin requires between 1 and 100 episodes per selected task.")
    native = root / "scripts/eval_policy_xpolicylab.py"
    if not native.is_file():
        raise FileNotFoundError(native)
    config_dir = root / "env_cfg/task_config"
    horizons = yaml.safe_load((config_dir / "_eval_step_limit.yml").read_text(encoding="utf-8"))
    tasks = list(horizons)
    if task_name is not None:
        if task_name not in horizons:
            raise ValueError(f"Unknown RoboTwin task {task_name}.")
        tasks = [task_name]
    first_seed = 100000 * (1 + seed)
    if seed < 0 or first_seed + 10_000 * count > 2**32:
        raise ValueError("EVALUATION.scene_seed is outside RoboTwin's seed range.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    shared_files = (
        native, config_dir / "_eval_step_limit.yml", config_dir / "_camera_config.yml",
        config_dir / "_embodiment_config.yml", root / "envs/_base_task.py",
        root / "envs/robot/robot.py", root / "envs/robot/planner.py",
        root / "description/utils/generate_episode_instructions.py",
    )
    specs = []
    for phase, suite in selected:
        for task in tasks:
            files = (*shared_files, config_dir / f"{suite}.yml", root / f"envs/{task}.py")
            digest = hashlib.sha256(b"".join(hashlib.sha256(path.read_bytes()).digest()
                                             for path in files)).hexdigest()
            identity = {
                "episode_protocol": PROTOCOL_ID, "robotwin_revision": revision,
                "source_digest": digest, "task_name": task, "task_config": suite,
                "phase": phase, "seed": seed, "max_steps": int(horizons[task]),
            }
            specs.append({
                "path": str(directory / str(seed) / suite / f"{task}.json"),
                "identity": identity, "count": count, "first_seed": first_seed,
            })
    return tasks, specs


def read_scene_manifest(spec):
    path = Path(spec["path"])
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except ValueError as error:
        raise ValueError(f"Invalid RoboTwin scene manifest {path}.") from error
    if not isinstance(manifest, dict) or manifest.get("identity") != spec["identity"]:
        raise ValueError(f"RoboTwin scene manifest does not match the runtime: {path}. "
                         "Choose a new EVALUATION.scene_manifest_dir and prepare it.")
    return validate_scene_records(manifest.get("scenes"), path, first_seed=spec["first_seed"])


def validate_scene_records(scenes, source, *, first_seed=0):
    previous_seed = first_seed - 1
    if not isinstance(scenes, list) or len(scenes) > 100:
        raise ValueError(f"Invalid RoboTwin scene records in {source}.")
    for scene in scenes:
        if (not isinstance(scene, dict) or set(scene) != {"scene_seed", "instruction"}
                or type(scene["scene_seed"]) is not int
                or not previous_seed < scene["scene_seed"] < 2**32
                or not isinstance(scene["instruction"], str) or not scene["instruction"].strip()):
            raise ValueError(f"Invalid RoboTwin scene record in {source}: {scene!r}.")
        previous_seed = scene["scene_seed"]
    return scenes


def export_scene_manifest(specs, destination):
    from experiments.result_io import write_json_atomic

    suites = {}
    for spec in specs:
        scenes = read_scene_manifest(spec)
        count = spec["count"]
        if len(scenes) < count:
            raise RuntimeError(f"RoboTwin scene manifest {spec['path']} has {len(scenes)}/{count} scenes.")
        suite, task = spec["identity"]["task_config"], spec["identity"]["task_name"]
        suites.setdefault(suite, {})[task] = scenes[:count]
    write_json_atomic(destination, suites, newline=True, ensure_ascii=False)


def load_scene_jobs(specs, manifest_file=None):
    from experiments.result_io import episode_jobs

    if manifest_file is not None:
        bundled = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(bundled, dict):
            raise ValueError(f"Invalid RoboTwin scene manifest {manifest_file}.")

    jobs = []
    for spec in specs:
        identity = spec["identity"]
        suite, task = identity["task_config"], identity["task_name"]
        count = spec["count"]
        if manifest_file is None:
            source = spec["path"]
            scenes = read_scene_manifest(spec)
        else:
            source = f"{manifest_file} ({suite}/{task})"
            task_records = bundled.get(suite, {})
            if not isinstance(task_records, dict):
                raise ValueError(f"Invalid RoboTwin suite in {source}.")
            scenes = validate_scene_records(task_records.get(task, []), source)
        if len(scenes) < count:
            message = f"RoboTwin scene manifest {source} has {len(scenes)}/{count} scenes."
            if manifest_file is None:
                message += " Run with MULTIRUN.create_only=true and the same scene and task options."
            raise ValueError(message)
        base_jobs = episode_jobs(identity, count, identity["max_steps"], PROTOCOL_ID)
        jobs.extend({**job, **scene} for job, scene in zip(base_jobs, scenes))
    return jobs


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
