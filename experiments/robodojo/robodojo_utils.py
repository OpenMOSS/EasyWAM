# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo task discovery, configuration and launcher helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.result_io import write_jsonl

from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]


TASK_EPISODES = {
    'align_blocks': 50,
    'arrange_largest_number': 25,
    'arrange_largest_number_random': 25,
    'build_tower': 50,
    'classify_objects': 50,
    'classify_objects_by_language': 50,
    'cover_blocks': 50,
    'deposit_coin': 50,
    'fasten_screws': 50,
    'fill_egg_holder': 50,
    'fill_pen_holder': 50,
    'fold_clothes': 25,
    'fold_clothes_random': 25,
    'general_pickup': 50,
    'hang_mugs': 25,
    'hang_mugs_random': 25,
    'imitate_sorting_sequence': 50,
    'insert_key': 50,
    'insert_tubes': 50,
    'make_kong': 50,
    'make_toast': 25,
    'make_toast_random': 25,
    'match_and_pick_from_conveyor': 50,
    'organize_table': 50,
    'pack_objects_into_box': 25,
    'pack_objects_into_box_random': 25,
    'pick_from_conveyor_by_image': 50,
    'play_Xylophone': 50,
    'play_stacking_toy': 50,
    'play_tic_tac_toe': 50,
    'plug_in_charger': 50,
    'pour_balls_into_vase': 50,
    'pour_by_language': 50,
    'pour_liquid_into_cup': 25,
    'pour_liquid_into_cup_random': 25,
    'press_by_number': 50,
    'push_T': 25,
    'push_T_random': 25,
    'put_bottles_into_dustbin': 50,
    'solve_equation': 50,
    'sort_nesting_dolls_by_size': 25,
    'sort_nesting_dolls_by_size_random': 25,
    'stack_blocks': 25,
    'stack_blocks_by_language': 50,
    'stack_blocks_random': 25,
    'stack_bowls': 25,
    'stack_bowls_random': 25,
    'store_laptop_and_headphones': 25,
    'store_laptop_and_headphones_random': 25,
    'store_tools_in_toolbox': 50,
    'swap_T': 50,
    'swap_blocks': 50,
    'sweep_blocks': 25,
    'sweep_blocks_random': 25,
}

BASE_TASKS = tuple(task for task in TASK_EPISODES if not task.endswith("_random"))
RANDOM_TASKS = tuple(task for task in TASK_EPISODES if task.endswith("_random"))
SUITES = {"arx_x5": BASE_TASKS, "arx_x5_randomized": RANDOM_TASKS}


def _resolve_path(path_str: str, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(path_str)))
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def validate_robodojo_root(root: Path, *, eval_script: str, env_cfg_type: str) -> Path:
    root = root.expanduser().resolve()
    required = (
        "scripts/internal/task_inventory.py",
        eval_script,
        f"env_cfg/{env_cfg_type}.yml",
        "XPolicyLab/client_server/ws/model_server.py",
    )
    missing = [item for item in required if not (root / item).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Invalid RoboDojo checkout at {root}; missing: {', '.join(missing)}"
        )
    return root


def load_inventory(root: Path) -> list[dict]:
    result = subprocess.run(
        [sys.executable, str(root / "scripts/internal/task_inventory.py"), "--format", "json", "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    records = payload.get("tasks")
    if not isinstance(records, list) or not records:
        raise ValueError("RoboDojo task inventory is empty or malformed.")
    return [record for record in records if record.get("runnable")]


def _resolve_dataset_stats_path(cfg: DictConfig, checkpoint: Path) -> Path:
    value = cfg.EVALUATION.dataset_stats_path
    explicit = None
    if value is not None and str(value).strip().lower() not in {"", "none", "null"}:
        explicit = _resolve_path(str(value))
    candidates = ([explicit] if explicit is not None else []) + [
        (parent / "dataset_stats.json").resolve()
        for parent in list(checkpoint.parents)[:4]
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Pass "
        "EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _checkpoint_tag(checkpoint: Path) -> str:
    parts = checkpoint.parts
    if "runs" in parts:
        index = parts.index("runs")
        if index + 2 < len(parts):
            return f"{parts[index + 1]}_{parts[index + 2]}"
    return checkpoint.stem


def select_protocol_tasks(records, task_name, suites, episode_override):
    if not suites or len(set(suites)) != len(suites) or any(suite not in SUITES for suite in suites):
        raise ValueError(f"Select distinct RoboDojo suites from {tuple(SUITES)}.")
    available = {record["name"]: record["dimension"] for record in records}
    jobs = []
    for suite in suites:
        for name in SUITES[suite]:
            if task_name is not None and name != task_name:
                continue
            if name not in available:
                raise ValueError(f"The simulator is missing the selected task {name}.")
            native = TASK_EPISODES[name]
            count = native if episode_override is None else episode_override
            if not 1 <= count <= native:
                raise ValueError(f"{name} requires between 1 and {native} selected layouts.")
            jobs.append({"task_name": name, "dimension": available[name],
                         "suite": suite, "seed": 1, "episodes": count})
    return jobs


def create_task_file(path: Path, jobs: list[dict]) -> Path:
    """Write all selected task/seed jobs; resume filtering happens separately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, jobs)
    print(f"Task list created: {path} ({len(jobs)} jobs)")
    return path


def _sim_launch(
    *, root: Path, eval_script: str, task_name: str, seed: int, episodes: int, env_cfg_type: str,
    checkpoint_tag: str, physical_gpu: int, port: int, sim_env: str | None,
    sim_envs_per_gpu: int, run_id: str, layout_ids: list[int], save_video: bool,
) -> tuple[list[str], dict[str, str]]:
    command = [
        "python", "-u", str(Path(__file__).with_name("eval_robodojo_worker.py")),
        "--task_name", task_name, "--env_cfg_type", env_cfg_type,
        "--num_envs", str(sim_envs_per_gpu), "--enable_cameras",
        "--kit_args", " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
        "--device_id", "0", "--policy_name", "easywam_policy",
        "--host", "127.0.0.1", "--port", str(port), "--protocol", "ws",
        "--policy_server_url", f"ws://127.0.0.1:{port}",
        "--additional_info", f"ckpt_name={checkpoint_tag},action_type=joint",
        "--seed", str(seed), "--headless",
    ]
    if sim_env:
        command = ["conda", "run", "--no-capture-output", "-n", sim_env, *command]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(root), str(root / "XPolicyLab"), env.get("PYTHONPATH", ""))
    )
    env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    env["EVAL_NUM"] = str(episodes)
    env["ROBODOJO_RUN_ID"] = run_id
    env["ROBODOJO_LAYOUT_IDS"] = json.dumps(layout_ids)
    env["EASYWAM_ROBODOJO_EVAL_SCRIPT"] = eval_script
    env["EASYWAM_ROBODOJO_SAVE_VIDEO"] = "1" if save_video else "0"
    env["PYTHONUNBUFFERED"] = "1"
    return command, env


def policy_config(cfg: DictConfig, checkpoint: Path, dataset_stats: Path) -> str:
    from easywam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    values = OmegaConf.to_container(cfg, resolve=True)
    values["ckpt"] = str(checkpoint)
    values["EVALUATION"]["dataset_stats_path"] = str(dataset_stats)
    return json.dumps(values)


def server_command(sim_root: Path, port: int, config: str) -> list[str]:
    return [
        sys.executable, "-u", str(Path(__file__).with_name("policy.py")),
        "--sim-root", str(sim_root), "--port", str(port), "--config", config,
    ]
