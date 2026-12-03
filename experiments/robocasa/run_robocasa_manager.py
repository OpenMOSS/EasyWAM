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

from experiments.render_backend import (  # noqa: E402
    configure_mujoco_worker_env,
)
from experiments.robocasa.robocasa_utils import load_official_jobs, write_environment_metadata  # noqa: E402
from experiments.robocasa.result_utils import summarize_results, valid_result_path  # noqa: E402
from experiments.rollout_pool import (
    build_pool_slots,
    evaluation_directory,
    resolve_gpu_ids,
    run_worker_pools,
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
    jobs: list[tuple[str, str]],
    task_choice: str,
    output_dir: Path,
) -> None:
    split = str(cfg.EVALUATION.split)
    expected_episodes = int(cfg.EVALUATION.num_trials)
    pending = [
        f"{task_set},{task_name}"
        for task_set, task_name in jobs
        if valid_result_path(
            output_dir, task_set, task_name, split, expected_episodes
        )
        is None
    ]
    print(f"Completed tasks: {len(jobs) - len(pending)}; pending tasks: {len(pending)}")
    if not pending:
        summarize_results(
            output_dir, jobs, split=split, expected_episodes=expected_episodes
        )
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
    slots, env_slots = build_pool_slots(
        gpu_ids, workers_per_gpu=workers_per_gpu,
        sim_envs_per_gpu=cfg.MULTIRUN.sim_envs_per_gpu, pending_jobs=len(pending),
    )

    worker_dir = output_dir / "workers"
    log_dir = output_dir / "logs"
    worker_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    shared_task_path = worker_dir / "pending_tasks.csv"
    shared_task_path.write_text("\n".join(pending) + "\n", encoding="utf-8")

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
            configure_render=configure_mujoco_worker_env,
        )
    finally:
        summarize_results(
            output_dir, jobs, split=split, expected_episodes=expected_episodes
        )

    if any(valid_result_path(output_dir, task_set, task_name, split, expected_episodes) is None
           for task_set, task_name in jobs):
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
        robocasa_root = Path(str(cfg.EVALUATION.robocasa_root)).expanduser().resolve()
        task_sets = [str(value) for value in cfg.MULTIRUN.task_sets]
        jobs, _ = load_official_jobs(task_sets, robocasa_root)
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
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        write_environment_metadata(
            output_dir / "robocasa_environment.json", robocasa_root
        )
        if bool(cfg.MULTIRUN.get("create_only", False)):
            return
        task_choice = HydraConfig.get().runtime.choices.get("task")
        if not task_choice:
            raise ValueError("Hydra task choice is empty.")
        run_evaluation(cfg, jobs, str(task_choice), output_dir)


if __name__ == "__main__":
    main()
