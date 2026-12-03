"""RoboTwin manager using persistent model-server workers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.result_io import read_episode, write_jsonl
from experiments.robotwin.result_utils import summarize_results
from experiments.robotwin.robotwin_utils import (
    _resolve_path, build_episode_manifest, select_task_phases,
)
from experiments.rollout_pool import (
    build_pool_slots,
    evaluation_directory,
    resolve_gpu_ids,
    run_worker_pools,
)

WORKER_ENTRY = PROJECT_ROOT / "experiments" / "robotwin" / "eval_robotwin_worker.py"


def _is_blocked_override(raw: str) -> bool:
    key = raw.split("=", 1)[0].lstrip("+~")
    return key in {
        "ckpt",
        "gpu_id",
        "EVALUATION.output_dir",
        "EVALUATION.task_name",
    } or key.startswith(
        ("MULTIRUN.", "WORKER.", "hydra.")
    )


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_robotwin.yaml",
)
def main(cfg: DictConfig) -> None:
    create_only = bool(cfg.MULTIRUN.create_only)
    checkpoint = _resolve_path(str(cfg.ckpt)) if cfg.ckpt is not None else None
    if not create_only and (checkpoint is None or not checkpoint.is_file()):
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint}")
    install_dir = _resolve_path(str(cfg.EVALUATION.robotwin_runtime))
    selected = select_task_phases(cfg.MULTIRUN.task_configs)
    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir))
    with evaluation_directory(output_dir, cfg):
        tasks, episodes = build_episode_manifest(
            install_dir, output_dir, selected, int(cfg.EVALUATION.eval_num_episodes),
            cfg.EVALUATION.task_name, create_only=create_only,
        )
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        if create_only:
            print(f"Wrote {len(episodes)} RoboTwin episodes to {output_dir}.")
            return
        jobs = [job for job in episodes if read_episode(output_dir, job) is None]
        print(f"Completed episodes: {len(episodes) - len(jobs)}; pending episodes: {len(jobs)}")
        if not jobs:
            summarize_results(output_dir, tasks, selected, episodes)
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
            sim_envs_per_gpu=cfg.MULTIRUN.sim_envs_per_gpu, pending_jobs=len(jobs),
        )

        worker_dir = output_dir / "workers"
        log_dir = output_dir / "logs"
        worker_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        task_choice = HydraConfig.get().runtime.choices.get("task")
        extra = [
            value
            for value in HydraConfig.get().overrides.task
            if not _is_blocked_override(value)
        ]
        specs = []
        task_path = worker_dir / "pending_jobs.jsonl"
        write_jsonl(task_path, jobs)

        for slot in slots:
            worker_index = slot.worker_index
            gpu_id = slot.gpu_id
            command = [
                sys.executable,
                str(WORKER_ENTRY),
                f"task={task_choice}",
                f"ckpt={checkpoint}",
                f"gpu_id={gpu_id}",
                f"WORKER.task_file={task_path}",
                f"EVALUATION.output_dir={output_dir}",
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
            env.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")
            specs.append((command, PROJECT_ROOT, env))
        try:
            run_worker_pools(specs, env_slots=env_slots, task_file=task_path, log_dir=log_dir)
        finally:
            summarize_results(output_dir, tasks, selected, episodes)
        if any(read_episode(output_dir, job) is None for job in jobs):
            raise RuntimeError(f"RoboTwin evaluation incomplete; inspect {output_dir}")
        print(f"RoboTwin evaluation complete: {output_dir}")


if __name__ == "__main__":
    main()
