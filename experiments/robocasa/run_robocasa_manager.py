"""Multi-GPU manager for the official RoboCasa365 50-task benchmark."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_ENTRY = PROJECT_ROOT / "experiments" / "robocasa" / "eval_robocasa_worker.py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.rollout_pool import (
    build_pool_slots,
    configure_egl_worker_env,
    evaluation_directory,
    resolve_gpu_ids,
    run_eval_preflight,
    run_worker_pools,
)
from experiments.robocasa.result_utils import summarize_results, task_result_path
from experiments.robocasa.robocasa_utils import (
    CONSTRUCTOR_SEED, EPISODES_PER_TASK, NATIVE_ENVS, PROTOCOL_VERSION,
    ROLLOUT_LABEL_BASE, SCENE_SPLIT, TASKS, TASKS_BY_NAME,
)
from experiments.result_io import (
    aggregate_episodes,
    episode_jobs,
    prepare_episodes,
    read_episode,
    write_jsonl,
)


def create_task_file(path: Path, jobs: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(jobs)
    print(f"Task list created: {path} ({len(jobs)} tasks)")
    return path


def _is_blocked_override(raw: str) -> bool:
    key = raw.split("=", 1)[0].lstrip("+~")
    return key in {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.output_dir",
        "EVALUATION.task_name",
    } or key.startswith(("MULTIRUN.", "WORKER.", "hydra."))


def run_evaluation(
    cfg: DictConfig,
    tasks: dict,
    task_choice: str,
    output_dir: Path,
) -> None:
    split = str(cfg.EVALUATION.split)
    expected_episodes = int(cfg.EVALUATION.num_trials)
    pending = []
    completed = 0
    for group in tasks.values():
        missing = sum(read_episode(output_dir, episode) is None for episode in group)
        if missing:
            # Recreate the entire task's reset history after interruption.
            pending.append([group[start:start + NATIVE_ENVS]
                            for start in range(0, len(group), NATIVE_ENVS)])
        completed += len(group) - missing

    def summarize():
        for (task_set, task_name), group in tasks.items():
            aggregate_episodes(
                output_dir, group, task_result_path(output_dir, task_set, task_name),
                {"task_set": task_set, "task_name": task_name, "split": split},
            )
        summarize_results(output_dir, tasks, split=split, expected_episodes=expected_episodes)

    total = len(tasks) * expected_episodes
    print(f"Completed episodes: {completed}; pending episodes: {total - completed}")
    if not pending:
        summarize()
        return

    num_gpus = int(cfg.MULTIRUN.num_gpus)
    gpu_ids = resolve_gpu_ids(
        num_gpus=num_gpus,
        gpu_ids=cfg.MULTIRUN.get("gpu_ids"),
    )
    workers_per_gpu = int(cfg.MULTIRUN.workers_per_gpu)
    batch_size = int(cfg.MULTIRUN.inference_batch_size)
    if batch_size <= 0:
        raise ValueError(
            "inference_batch_size must be positive."
        )
    envs_per_gpu = int(cfg.MULTIRUN.sim_envs_per_gpu)
    if envs_per_gpu < NATIVE_ENVS or envs_per_gpu % NATIVE_ENVS:
        raise ValueError(f"MULTIRUN.sim_envs_per_gpu must be a positive multiple of {NATIVE_ENVS}.")
    slots, env_slots = build_pool_slots(
        gpu_ids, workers_per_gpu=workers_per_gpu,
        sim_envs_per_gpu=envs_per_gpu // NATIVE_ENVS, pending_jobs=len(pending),
    )

    worker_dir = output_dir / "workers"
    log_dir = output_dir / "logs"
    worker_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    shared_task_path = worker_dir / "pending_groups.jsonl"
    write_jsonl(shared_task_path, pending)

    extra = [
        value
        for value in HydraConfig.get().overrides.task
        if not _is_blocked_override(value)
    ]

    specs = []
    try:
        for slot in slots:
            worker_index = slot.worker_index
            gpu_id = slot.gpu_id
            command = [
                sys.executable,
                str(WORKER_ENTRY),
                f"task={task_choice}",
                f"ckpt={cfg.ckpt}",
                f"gpu_id={gpu_id}",
                f"EVALUATION.output_dir={output_dir}",
                f"WORKER.task_file={shared_task_path}",
                f"WORKER.worker_index={worker_index}",
                f"MULTIRUN.workers_per_gpu={workers_per_gpu}",
                f"MULTIRUN.inference_batch_size={batch_size}",
                f"MULTIRUN.inference_batch_wait_ms={float(cfg.MULTIRUN.inference_batch_wait_ms)}",
                f"MULTIRUN.prompt_cache_size={int(cfg.MULTIRUN.prompt_cache_size)}",
                *extra,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env.setdefault("PYTHONFAULTHANDLER", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            specs.append((command, PROJECT_ROOT, env))
        run_worker_pools(
            specs, env_slots=env_slots, task_file=shared_task_path, log_dir=log_dir,
            configure_render=configure_egl_worker_env,
        )
    finally:
        summarize()

    if any(read_episode(output_dir, job) is None for group in tasks.values() for job in group):
        raise RuntimeError(f"RoboCasa evaluation incomplete; inspect {output_dir}")


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_robocasa.yaml",
)
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None and not bool(cfg.MULTIRUN.get("create_only", False)):
        raise ValueError("ckpt must not be None.")
    output_dir = Path(
        os.path.expandvars(os.path.expanduser(str(cfg.EVALUATION.output_dir)))
    ).resolve()
    with evaluation_directory(output_dir, cfg):
        output_dir.mkdir(parents=True, exist_ok=True)
        task_sets = list(cfg.MULTIRUN.task_sets)
        if (not task_sets or len(set(task_sets)) != len(task_sets)
                or set(task_sets) - {task.split for task in TASKS}):
            raise ValueError("Select distinct RoboCasa365 task sets.")
        jobs = [(task.split, task.name) for task in TASKS if task.split in task_sets]
        count = int(cfg.EVALUATION.num_trials)
        if not NATIVE_ENVS <= count <= EPISODES_PER_TASK or count % NATIVE_ENVS:
            raise ValueError(f"EVALUATION.num_trials must be a multiple of {NATIVE_ENVS} up to {EPISODES_PER_TASK}.")
        if cfg.EVALUATION.split != SCENE_SPLIT:
            raise ValueError(f"RoboCasa365 requires the {SCENE_SPLIT} scene split.")
        requested_task = cfg.EVALUATION.get("task_name")
        if requested_task:
            jobs = [job for job in jobs if job[1] == str(requested_task)]
            if not jobs:
                raise ValueError(
                    f"EVALUATION.task_name={requested_task!r} is not in {task_sets}."
                )
        task_file_value = cfg.MULTIRUN.get("task_file")
        task_file = (
            Path(str(task_file_value)).expanduser().resolve()
            if task_file_value
            else output_dir / "tasks.csv"
        )
        create_task_file(task_file, jobs)
        tasks = {}
        for task_set, task_name in jobs:
            episodes = list(episode_jobs(
                {"task_set": task_set, "task_name": task_name, "split": SCENE_SPLIT},
                count, TASKS_BY_NAME[task_name].horizon, PROTOCOL_VERSION,
            ))
            for job in episodes:
                index = job["episode_id"]
                job.update(
                    slot=index % NATIVE_ENVS,
                    stream_episode=index // NATIVE_ENVS,
                    constructor_seed=CONSTRUCTOR_SEED + index % NATIVE_ENVS,
                    rollout_label=ROLLOUT_LABEL_BASE + index,
                )
            tasks[task_set, task_name] = episodes
        prepare_episodes(output_dir, (job for group in tasks.values() for job in group))
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        if bool(cfg.MULTIRUN.get("create_only", False)):
            return
        source = Path(str(cfg.EVALUATION.robocasa_root)).expanduser().resolve()
        if not (source / "robocasa/wrappers/gym_wrapper.py").is_file():
            raise FileNotFoundError(f"RoboCasa Gym wrapper is missing under {source}.")
        simulator_python = cfg.EVALUATION.sim_python or sys.executable
        environment = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), environment.get("PYTHONPATH"))))
        run_eval_preflight(
            [str(Path(simulator_python).expanduser().absolute()), str(WORKER_ENTRY.with_name("simulator.py")), "--verify"],
            env=environment,
        )
        task_choice = HydraConfig.get().runtime.choices.get("task")
        if not task_choice:
            raise ValueError("Hydra task choice is empty.")
        run_evaluation(cfg, tasks, str(task_choice), output_dir)


if __name__ == "__main__":
    main()
