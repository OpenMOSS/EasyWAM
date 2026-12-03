"""RoboDojo task discovery, configuration and launcher helpers."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from experiments.result_io import write_jsonl

from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(path_str: str, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(path_str)))
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def validate_robodojo_root(root: Path, *, eval_script: str, env_cfg_type: str) -> Path:
    root = root.expanduser().resolve()
    required = (
        "scripts/internal/task_inventory.py",
        "scripts/internal/summarize_result.py",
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


def install_policy_adapter(root: Path) -> Path:
    """Install only our small simulator-side adapter; never overwrite foreign files."""
    policy_source = Path(__file__).with_name("easywam_policy")
    destination = root / "XPolicyLab" / "policy" / "easywam_policy"
    for name in ("deploy.py", "deploy.yml"):
        source = policy_source / name
        target = destination / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Refusing to overwrite a different policy adapter: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("deploy.py", "deploy.yml"):
        target = destination / name
        if not target.exists():
            shutil.copy2(policy_source / name, target)
    return destination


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


def _select_jobs(records: list[dict], task_name: str | None, seeds: list[int], episode_override: int | None) -> list[dict]:
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a nonempty list of distinct non-negative integers.")
    names = {str(record["name"]) for record in records}
    if task_name and task_name not in names:
        raise ValueError(f"Unknown RoboDojo task: {task_name}")
    selected = records
    if task_name:
        selected = [
            record for record in records
            if record["name"] == task_name
            or (record["name"] == f"{task_name}_random" and task_name + "_random" in names)
        ]
    jobs = []
    for record in selected:
        name = str(record["name"])
        dimension = str(record["dimension"])
        for seed in seeds:
            jobs.append({
                "task_name": name,
                "dimension": dimension,
                "seed": int(seed),
                "episodes": expected_episodes(name, episode_override, dimension),
            })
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
    sim_envs_per_gpu: int, run_id: str,
) -> tuple[list[str], dict[str, str]]:
    command = [
        "python", "-u", str(root / eval_script),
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
    env["PYTHONUNBUFFERED"] = "1"
    return command, env


def expected_episodes(
    task_name: str, override: int | None = None, dimension: str | None = None
) -> int:
    native = 25 if dimension == "generalization" or task_name.endswith("_random") else 50
    if override is not None:
        if override <= 0:
            raise ValueError("eval_num_episodes must be positive.")
        return min(override, native)
    return native
