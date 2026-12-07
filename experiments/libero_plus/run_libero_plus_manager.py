"""Multi-GPU manager for the full LIBERO-Plus robustness benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_ENTRY = PROJECT_ROOT / "experiments" / "libero_plus" / "eval_libero_plus_worker.py"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.simulator import activate_checkout
from experiments.libero_plus.libero_plus_utils import (  # noqa: E402
    get_max_steps,
    load_libero_plus_catalog,
    select_tasks,
)
from experiments.libero_plus.result_utils import result_path, summarize_results
from experiments.rollout_pool import (
    build_pool_slots,
    configure_osmesa_worker_env,
    evaluation_directory,
    resolve_gpu_ids,
    run_worker_pools,
)
from experiments.result_io import (
    aggregate_episodes,
    episode_jobs,
    prepare_episodes,
    read_episode,
    write_jsonl,
)


def _resolve_path(value: str) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(value))).resolve()


def _string_override(key: str, value: Any) -> str:
    return f"{key}={json.dumps(str(value))}"


def _optional_list(value) -> Optional[list[Any]]:
    if value is None:
        return None
    return list(value)


def _resolve_task_choice() -> str:
    choice = HydraConfig.get().runtime.choices.get("task")
    if choice is None or not str(choice).strip():
        raise ValueError(
            "Hydra task choice is empty; select a task from configs/task/ with task=<task-name> "
            "or another LIBERO task."
        )
    return str(choice)


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    blocked = {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.output_dir",
        "EVALUATION.dataset_stats_path",
    }
    return (
        key in blocked
        or key.startswith("MULTIRUN.")
        or key.startswith("WORKER.")
        or key.startswith("hydra.")
    )


def _collect_worker_overrides() -> list[str]:
    return [
        value
        for value in HydraConfig.get().overrides.task
        if not _is_blocked_override(value)
    ]


def _resolve_dataset_stats_path(cfg: DictConfig) -> Optional[Path]:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit is not None:
        return _resolve_path(str(explicit))
    if cfg.ckpt is None:
        return None
    checkpoint = _resolve_path(str(cfg.ckpt))
    for parent in list(checkpoint.parents)[:4]:
        candidate = parent / "dataset_stats.json"
        if candidate.is_file():
            return candidate.resolve()
    return None


def _run_workers(
    cfg: DictConfig,
    *,
    output_dir: Path,
    task_choice: str,
    checkpoint: Path,
    dataset_stats: Path,
    pending: list[dict],
) -> None:
    num_gpus = int(cfg.MULTIRUN.get("num_gpus", 1))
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
    extra_overrides = _collect_worker_overrides()
    specs = []
    shared_task_path = worker_dir / "pending_episodes.jsonl"
    write_jsonl(shared_task_path, pending, sort_keys=True)

    for slot in slots:
        worker_index = slot.worker_index
        gpu_id = slot.gpu_id
        command = [
            sys.executable,
            str(WORKER_ENTRY),
            f"task={task_choice}",
            _string_override("ckpt", checkpoint),
            _string_override("EVALUATION.output_dir", output_dir),
            _string_override("EVALUATION.dataset_stats_path", dataset_stats),
            f"gpu_id={gpu_id}",
            _string_override("WORKER.task_file", shared_task_path),
            f"WORKER.worker_index={worker_index}",
            f"MULTIRUN.workers_per_gpu={workers_per_gpu}",
            f"MULTIRUN.inference_batch_size={batch_size}",
            f"MULTIRUN.inference_batch_wait_ms={float(cfg.MULTIRUN.inference_batch_wait_ms)}",
            f"MULTIRUN.prompt_cache_size={int(cfg.MULTIRUN.prompt_cache_size)}",
            *extra_overrides,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env.setdefault("PYTHONFAULTHANDLER", "1")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")
        specs.append((command, PROJECT_ROOT, env))
    run_worker_pools(
        specs, env_slots=env_slots, task_file=shared_task_path, log_dir=log_dir, configure_render=configure_osmesa_worker_env,
    )


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_libero_plus.yaml",
)
def main(cfg: DictConfig) -> None:
    if int(cfg.EVALUATION.num_trials) != 1:
        raise ValueError("Official LIBERO-Plus evaluation requires EVALUATION.num_trials=1.")
    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir))
    with evaluation_directory(output_dir, cfg):
        activate_checkout(cfg.EVALUATION.libero_root, output_dir / "runtime/libero_config", prepare=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        suite_names = [str(value) for value in cfg.MULTIRUN.task_suite_names]
        catalog = load_libero_plus_catalog(suite_names)
        tasks = select_tasks(
            catalog.tasks_by_suite,
            categories=_optional_list(cfg.MULTIRUN.get("categories")),
            difficulty_levels=_optional_list(cfg.MULTIRUN.get("difficulty_levels")),
            task_ids=_optional_list(cfg.MULTIRUN.get("task_ids")),
        )
        task_choice = _resolve_task_choice()
        checkpoint = None if cfg.ckpt is None else _resolve_path(str(cfg.ckpt))
        dataset_stats = _resolve_dataset_stats_path(cfg)

        if not bool(cfg.MULTIRUN.get("create_only", False)):
            if checkpoint is None or not checkpoint.is_file():
                raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
            if dataset_stats is None or not dataset_stats.is_file():
                raise FileNotFoundError(
                    "dataset_stats.json was not found. Pass EVALUATION.dataset_stats_path explicitly."
                )

        groups = {
            task: list(episode_jobs(task.to_dict(), 1, get_max_steps(task.suite, cfg.EVALUATION.get("max_steps")),
                                    "roboscope-libero-plus"))
            for task in tasks
        }
        jobs = prepare_episodes(output_dir, (job for group in groups.values() for job in group))

        def summarize():
            for task, group in groups.items():
                aggregate_episodes(
                    output_dir, group, result_path(output_dir, task),
                    {**task.to_dict(), "task_suite": task.suite},
                )
            summarize_results(output_dir)

        write_jsonl(output_dir / "tasks.jsonl", (task.to_dict() for task in tasks), sort_keys=True)
        OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))

        print(f"LIBERO-Plus classification: {catalog.classification_path}")
        print(f"Selected tasks: {len(tasks)}")
        print(f"Output directory: {output_dir}")
        if bool(cfg.MULTIRUN.get("create_only", False)):
            print("create_only=true: validated installation and wrote task manifests.")
            return

        pending = [job for job in jobs if read_episode(output_dir, job) is None]
        print(f"Completed episodes: {len(jobs) - len(pending)}; pending episodes: {len(pending)}")
        if not pending:
            summarize()
            return
        try:
            _run_workers(
                cfg,
                output_dir=output_dir,
                task_choice=task_choice,
                checkpoint=checkpoint,
                dataset_stats=dataset_stats,
                pending=pending,
            )
        finally:
            summarize()
        remaining = [job for job in pending if read_episode(output_dir, job) is None]
        if remaining:
            raise RuntimeError(
                f"Workers exited but {len(remaining)} episode results are missing. "
                f"Inspect the worker logs in {output_dir}."
            )


if __name__ == "__main__":
    main()
